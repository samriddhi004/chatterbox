import time
import torch
import torchaudio
import psutil
import json
import numpy as np
from datetime import datetime
from pathlib import Path
from chatterbox.tts import ChatterboxTTS
import threading
import re
from typing import List

# Define the sentence split regex globally for use in split_text_by_sentence
SENTENCE_SPLIT_REGEX = re.compile(r'([.!?])\s+')
MAX_CHUNK_SIZE = 400
try:
    import GPUtil
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    print("Warning: GPUtil not installed. GPU monitoring will be limited.")

class ResourceMonitor:
    """Monitor CPU, GPU, and memory usage during inference"""
    def __init__(self, interval=0.1):
        self.interval = interval
        self.monitoring = False
        self.cpu_usage = []
        self.gpu_usage = []
        self.gpu_memory = []
        self.ram_usage = []
        self.thread = None
    
    def _monitor(self):
        while self.monitoring:
            self.cpu_usage.append(psutil.cpu_percent(interval=None))
            self.ram_usage.append(psutil.virtual_memory().percent)
            
            if torch.cuda.is_available():
                self.gpu_memory.append(torch.cuda.memory_allocated() / (1024**3))
            
            if GPU_AVAILABLE:
                try:
                    gpus = GPUtil.getGPUs()
                    if gpus:
                        self.gpu_usage.append(gpus[0].load * 100)
                except:
                    pass
            
            time.sleep(self.interval)
    
    def start(self):
        self.monitoring = True
        self.cpu_usage = []
        self.gpu_usage = []
        self.gpu_memory = []
        self.ram_usage = []
        self.thread = threading.Thread(target=self._monitor)
        self.thread.daemon = True
        self.thread.start()
    
    def stop(self):
        self.monitoring = False
        if self.thread:
            self.thread.join(timeout=1.0)
    
    def get_stats(self):
        return {
            "cpu_avg": np.mean(self.cpu_usage) if self.cpu_usage else 0,
            "cpu_max": np.max(self.cpu_usage) if self.cpu_usage else 0,
            "gpu_avg": np.mean(self.gpu_usage) if self.gpu_usage else 0,
            "gpu_max": np.max(self.gpu_usage) if self.gpu_usage else 0,
            "gpu_memory_avg_gb": np.mean(self.gpu_memory) if self.gpu_memory else 0,
            "gpu_memory_max_gb": np.max(self.gpu_memory) if self.gpu_memory else 0,
            "ram_avg": np.mean(self.ram_usage) if self.ram_usage else 0,
            "ram_max": np.max(self.ram_usage) if self.ram_usage else 0,
        }

class ComprehensiveBenchmark:
    # Removed docs_dir from init as paths are now passed directly to run_single_test
    def __init__(self, device="cuda", output_dir="CLONE_CHUNKcomprehensive_benchmark_results"):
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        print("="*70)
        print("COMPREHENSIVE CHATTERBOX TTS BENCHMARK")
        print("="*70)
        
        self.system_info = self._get_system_info()
        self._print_system_info()
        
        # Measure model loading time (startup overhead)
        print("\n[1/3] Measuring Model Load Time (Startup Overhead)...")
        self.model = None
        self.model_load_time = self._measure_model_load_time()
        
        # Measure warm-up time
        print("\n[2/3] Measuring Warm-up Time...")
        self.warmup_time = self._measure_warmup_time()
        
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "system_info": self.system_info,
            "startup_metrics": {
                "model_load_time": self.model_load_time,
                "warmup_time": self.warmup_time,
                "total_startup_overhead": self.model_load_time + self.warmup_time
            },
            "test_results": []
        }
    
    def _get_system_info(self):
        info = {
            "cuda_available": torch.cuda.is_available(),
            "cpu_count": psutil.cpu_count(),
            "ram_total_gb": psutil.virtual_memory().total / (1024**3),
        }
        
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            info["cuda_version"] = torch.version.cuda
            info["pytorch_version"] = torch.__version__
        
        return info
    
    def _print_system_info(self):
        print("\nSystem Configuration:")
        for key, value in self.system_info.items():
            print(f"  {key}: {value}")
    
    def _measure_model_load_time(self):
        """Measure cold start time"""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        start = time.time()
        self.model = ChatterboxTTS.from_pretrained(device=self.device)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        load_time = time.time() - start
        print(f"✓ Model loaded in {load_time:.2f}s")
        return load_time
    
    def _measure_warmup_time(self):
        """Measure first inference time (includes CUDA graph compilation, etc.)"""
        WARMUP_TEXT = "The quick brown fox jumps over the lazy dog. " * 10 
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        start = time.time()
        _ = self.model.generate(WARMUP_TEXT[:MAX_CHUNK_SIZE])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        warmup_time = time.time() - start
        print(f"✓ Warmup completed in {warmup_time:.2f}s")
        return warmup_time
    
    def _analyze_audio_quality(self, wav, sr):
        """Check for audio artifacts, glitches, noise"""
        audio = wav[0].numpy()
        
        # Check for clipping
        clipping_percent = (np.abs(audio) > 0.99).sum() / len(audio) * 100
        
        # Check for silence/dropouts (consecutive zeros)
        zero_runs = []
        current_run = 0
        for sample in audio:
            if abs(sample) < 0.001:
                current_run += 1
            else:
                if current_run > 0:
                    zero_runs.append(current_run)
                current_run = 0
        
        max_silence_samples = max(zero_runs) if zero_runs else 0
        max_silence_ms = (max_silence_samples / sr) * 1000
        
        # Check for abrupt changes (potential glitches)
        diff = np.abs(np.diff(audio))
        large_jumps = (diff > 0.1).sum()
        
        # RMS level check
        rms = np.sqrt(np.mean(audio**2))
        
        return {
            "clipping_percent": float(clipping_percent),
            "max_silence_ms": float(max_silence_ms),
            "large_amplitude_jumps": int(large_jumps),
            "rms_level": float(rms),
            "has_issues": clipping_percent > 1 or max_silence_ms > 200 or rms < 0.01
        }
    
    # === FIXED FUNCTION ===
    def split_text_by_sentence(self, text: str, max_chunk_size: int = 400) -> List[str]:
        """
        Split text into chunks of at most max_chunk_size characters at sentence boundaries.
        """
        if not text:
            return []
            
        # 1. Split into sentence fragments using a regex that keeps the punctuation mark
        parts = SENTENCE_SPLIT_REGEX.split(text)
        sentences = []
        for i in range(0, len(parts), 2):
            sentence = parts[i]
            if i + 1 < len(parts):
                # Add the delimiter back (., !, ?)
                sentence += parts[i+1]
            
            sentence = " ".join(sentence.split()).strip()
            if sentence:
                sentences.append(sentence)
        
        # 2. Group fragments into chunks based on max_chunk_size
        chunks = []
        current_chunk_sentences = []
        current_length = 0
        
        for sentence in sentences:
            sentence_len = len(sentence)
            # Check if adding this sentence exceeds the max size
            new_length = current_length + (len(" ") if current_chunk_sentences else 0) + sentence_len
            
            if new_length > max_chunk_size and current_chunk_sentences:
                # Close the current chunk and start a new one
                chunks.append(" ".join(current_chunk_sentences))
                current_chunk_sentences = [sentence]
                current_length = sentence_len
            else:
                # Add to current chunk
                current_chunk_sentences.append(sentence)
                current_length = new_length
        
        # Add the last chunk
        if current_chunk_sentences:
            chunks.append(" ".join(current_chunk_sentences))

        # 3. Clean up the ends of chunks (ensure period at the end if it was removed/missing)
        final_chunks = []
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            
            # Simple check: if the last character is a letter or number, add a period
            if re.match(r"[a-zA-Z0-9]", chunk[-1]):
                chunk += "."
            final_chunks.append(chunk)

        return final_chunks
    
    def _generate_chunked(self, text, max_chunk_size=400, silence_duration=0.3, **params):
        """Helper to chunk text and stitch audio to prevent memory explosion"""
        
        # 1. Remove lines starting with #
        text = "\n".join([line for line in text.split("\n") if not line.startswith("#")])
        
        # 2. Chunk text by newlines
        text_lines = [i.strip() for i in text.split("\n") if len(i.strip()) > 0]
        
        # 3. Split text into chunks (Calling as a method now)
        text_chunks = [self.split_text_by_sentence(line, max_chunk_size) for line in text_lines]
        
        # 4. Flatten list
        chunks = [item for sublist in text_chunks for item in sublist]
        
        # 5. Generate Audio
        audio_segments = []
        sr = self.model.sr
        silence_samples = int(sr * silence_duration)
        
        # Ensure silence is on the correct device
        silence_tensor = torch.zeros((1, silence_samples), device=self.device)
        
        print(f"  Total chunks: {len(chunks)}")
        for i, chunk in enumerate(chunks):
            # Pass parameters (CFG, Exag) from benchmark params
            print(f"  [{i+1}/{len(chunks)}] Generating: '{chunk[:50]}{'...' if len(chunk) > 50 else ''}'")
            
            # Generate
            chunk_output = self.model.generate(text=chunk, **params)
            
            # Device & Tensor safety check
            if not isinstance(chunk_output, torch.Tensor):
                chunk_wav = torch.tensor(chunk_output)
            else:
                chunk_wav = chunk_output
                
            chunk_wav = chunk_wav.to(self.device)
            
            if chunk_wav.dim() == 1:
                chunk_wav = chunk_wav.unsqueeze(0)
                
            audio_segments.append(chunk_wav)
            
            # Add silence (except after last chunk)
            if i < len(chunks) - 1:
                audio_segments.append(silence_tensor)
        
        # 6. Stitch together
        return torch.cat(audio_segments, dim=1)
    
    def benchmark_detailed(self, text, test_name, num_runs=1, save_audio=True, **generation_params):
        """
        Comprehensive benchmark with all requested metrics
        """
        print(f"\n{'='*70}")
        print(f"Test: {test_name}")
        print(f"Text: {len(text.split())} words, {len(text)} chars")
        print(f"Running {num_runs} iterations...")
        print("-"*70)
        
        results = {
            "ttfa": [],
            "total_inference_time": [],
            "audio_duration": [],
            "rtf": [],
            "audio_seconds_per_second": [],
            "resource_usage": [],
            "audio_quality": []
        }
        
        for run in range(num_runs):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            # Start resource monitoring
            monitor = ResourceMonitor(interval=0.05)
            monitor.start()
            
            # Measure inference time
            start_time = time.time()
            wav = None # Initialize wav here
            
            try:
                wav = self._generate_chunked(text, **generation_params)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                total_inference_time = time.time() - start_time
                wav = wav.cpu()
                # Stop monitoring
                monitor.stop()
                resource_stats = monitor.get_stats()
                
                # Calculate metrics
                audio_duration = len(wav[0]) / self.model.sr
                rtf = total_inference_time / audio_duration
                audio_per_second = audio_duration / total_inference_time
                
                # Analyze audio quality
                quality = self._analyze_audio_quality(wav, self.model.sr)
                
                # Store results
                # TTFA is approximated by the total time since streaming isn't implemented here
                results["ttfa"].append(total_inference_time) 
                results["total_inference_time"].append(total_inference_time)
                results["audio_duration"].append(audio_duration)
                results["rtf"].append(rtf)
                results["audio_seconds_per_second"].append(audio_per_second)
                results["resource_usage"].append(resource_stats)
                results["audio_quality"].append(quality)
                
                print(f"Run {run+1}/{num_runs}: "
                      f"Time={total_inference_time:.3f}s | "
                      f"RTF={rtf:.3f}x | "
                      f"Audio/sec={audio_per_second:.3f} | "
                      f"GPU={resource_stats['gpu_memory_max_gb']:.2f}GB")
            
            except Exception as e:
                print(f"✗ Run {run+1} failed: {e}")
                monitor.stop()
                continue
        
        if not results["rtf"]:
            print(f"✗ All runs failed for {test_name}")
            return None
        
        # Calculate averages
        summary = {
            "test_name": test_name,
            "text_length_words": len(text.split()),
            "text_length_chars": len(text),
            "num_runs": len(results["rtf"]),
            "generation_params": generation_params,
            
            # TTFA metrics
            "ttfa_avg": np.mean(results["ttfa"]),
            "ttfa_min": np.min(results["ttfa"]),
            "ttfa_max": np.max(results["ttfa"]),
            
            # Total inference time
            "inference_time_avg": np.mean(results["total_inference_time"]),
            "inference_time_std": np.std(results["total_inference_time"]),
            
            # RTF
            "rtf_avg": np.mean(results["rtf"]),
            "rtf_min": np.min(results["rtf"]),
            "rtf_max": np.max(results["rtf"]),
            
            # Audio generation rate
            "audio_seconds_per_second_avg": np.mean(results["audio_seconds_per_second"]),
            
            # Audio duration
            "audio_duration_avg": np.mean(results["audio_duration"]),
            
            # Resource utilization
            "cpu_avg": np.mean([r["cpu_avg"] for r in results["resource_usage"]]),
            "cpu_max": np.max([r["cpu_max"] for r in results["resource_usage"]]),
            "gpu_util_avg": np.mean([r["gpu_avg"] for r in results["resource_usage"]]) if GPU_AVAILABLE else 0,
            "gpu_util_max": np.max([r["gpu_max"] for r in results["resource_usage"]]) if GPU_AVAILABLE else 0,
            "gpu_memory_avg_gb": np.mean([r["gpu_memory_avg_gb"] for r in results["resource_usage"]]),
            "gpu_memory_max_gb": np.max([r["gpu_memory_max_gb"] for r in results["resource_usage"]]),
            "ram_util_avg": np.mean([r["ram_avg"] for r in results["resource_usage"]]),
            
            # Audio quality/stability
            "clipping_avg": np.mean([q["clipping_percent"] for q in results["audio_quality"]]),
            "max_silence_ms": np.max([q["max_silence_ms"] for q in results["audio_quality"]]),
            "has_audio_issues": any([q["has_issues"] for q in results["audio_quality"]]),
            "rms_level_avg": np.mean([q["rms_level"] for q in results["audio_quality"]])
        }
        
        # Save audio sample
        if save_audio and wav is not None:
            audio_path = self.output_dir / f"{test_name.replace(' ', '_')}.wav"
            torchaudio.save(str(audio_path), wav, self.model.sr)
            summary["audio_file"] = str(audio_path)
        
        self.results["test_results"].append(summary)
        
        # Print summary
        print(f"\n{'─'*70}")
        print(f"Summary:")
        print(f"  TTFA (approx):           {summary['ttfa_avg']:.3f}s")
        print(f"  Inference Time:          {summary['inference_time_avg']:.3f}s (±{summary['inference_time_std']:.3f}s)")
        print(f"  RTF:                     {summary['rtf_avg']:.3f}x {'✓' if summary['rtf_avg'] < 1.0 else '✗'}")
        print(f"  Audio sec/sec:           {summary['audio_seconds_per_second_avg']:.3f}")
        print(f"  GPU Memory:              {summary['gpu_memory_avg_gb']:.2f}GB")
        print(f"  Audio Quality:           {'Issues' if summary['has_audio_issues'] else '✓ Clean'}")
        print(f"{'─'*70}")
        
        return summary
    
    # === REMOVED run_comprehensive_suite ===
    
    def run_single_test(self, test_name: str, text_file_path: str, ref_audio_path: str, num_runs=1):
        """
        New method to run a single test based on provided file paths.
        """
        text_path = Path(text_file_path)
        audio_path = Path(ref_audio_path)

        if not text_path.exists():
            raise FileNotFoundError(f"Text file not found: {text_file_path}")
        if not audio_path.exists():
            raise FileNotFoundError(f"Reference audio file not found: {ref_audio_path}")
        
        with open(text_path, 'r', encoding='utf-8') as f:
            text = f.read()

        generation_params = {"audio_prompt_path": str(audio_path)}
        
        print("\n" + "="*70)
        print(f"Starting Single Test: {test_name}")
        print(f"Text File: {text_file_path}")
        print(f"Ref Audio: {ref_audio_path}")
        print("="*70)

        self.benchmark_detailed(text, test_name, num_runs=num_runs, **generation_params)

    def save_results(self):
        """Save detailed results"""
        if not self.results["test_results"]:
            print("No test results to save.")
            return

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save JSON
        json_file = self.output_dir / f"Iteration_2_benchmark_{timestamp}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2)
        
        # Generate detailed report
        report_file = self.output_dir / f"Iteration_2_report_{timestamp}.txt"
        self._generate_detailed_report(report_file)
        
        # Generate summary table
        summary_file = self.output_dir / f"Iteration_2_summary_table_{timestamp}.txt"
        self._generate_summary_table(summary_file)
        
        print(f"\n{'='*70}")
        print(f"✓ Results saved:")
        print(f"  JSON:    {json_file}")
        print(f"  Report:  {report_file}")
        print(f"  Summary: {summary_file}")
        print(f"  Audio:   {self.output_dir}/")
        print("="*70)
        
        return json_file, report_file
    
    def _generate_summary_table(self, filepath):
        """Generate easy-to-read summary table"""
        with open(filepath, 'w', encoding-'utf-8') as f:
            f.write("="*120 + "\n")
            f.write("COMPREHENSIVE BENCHMARK - SUMMARY TABLE\n")
            f.write("="*120 + "\n\n")
            
            # Header
            f.write(f"{'Test Name':<35} {'Words':>6} {'TTFA':>8} {'RTF':>8} {'Audio/s':>8} {'GPU MB':>8} {'Quality':>10}\n")
            f.write("-"*120 + "\n")
            
            for result in self.results['test_results']:
                name = result['test_name'][:33]
                words = result['text_length_words']
                ttfa = result['ttfa_avg']
                rtf = result['rtf_avg']
                audio_per_sec = result['audio_seconds_per_second_avg']
                gpu_mb = result['gpu_memory_avg_gb'] * 1024
                quality = "✓ Clean" if not result['has_audio_issues'] else "⚠️Issues"
                
                f.write(f"{name:<35} {words:>6} {ttfa:>7.2f}s {rtf:>7.3f}x {audio_per_sec:>7.2f} {gpu_mb:>7.0f} {quality:>10}\n")
            
            f.write("\n" + "="*120 + "\n")
            f.write(f"Startup Overhead: Model Load = {self.results['startup_metrics']['model_load_time']:.2f}s, ")
            f.write(f"Warmup = {self.results['startup_metrics']['warmup_time']:.2f}s\n")
            f.write("="*120 + "\n")
    
    def _generate_detailed_report(self, filepath):
        """Generate comprehensive report with all metrics"""
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("COMPREHENSIVE CHATTERBOX TTS BENCHMARK REPORT\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Timestamp: {self.results['timestamp']}\n\n")
            
            # System info
            f.write("SYSTEM CONFIGURATION\n")
            f.write("-"*70 + "\n")
            for key, value in self.system_info.items():
                f.write(f"{key}: {value}\n")
            f.write("\n")
            
            # Startup metrics
            startup = self.results['startup_metrics']
            f.write("STARTUP OVERHEAD ANALYSIS\n")
            f.write("-"*70 + "\n")
            f.write(f"Model Load Time:         {startup['model_load_time']:.2f}s\n")
            f.write(f"Warmup Time:             {startup['warmup_time']:.2f}s\n")
            f.write(f"Total Startup Overhead:  {startup['total_startup_overhead']:.2f}s\n\n")
            
            # Detailed results for each test
            f.write("DETAILED TEST RESULTS\n")
            f.write("="*70 + "\n\n")
            
            for result in self.results['test_results']:
                f.write(f"Test: {result['test_name']}\n")
                f.write(f"Text: {result['text_length_words']} words ({result['text_length_chars']} chars)\n")
                if result.get('generation_params'):
                    f.write(f"Parameters: {result['generation_params']}\n")
                f.write("-"*70 + "\n")
                
                f.write(f"\n1. Time-To-First-Audio (TTFA)\n")
                f.write(f"   Average:  {result['ttfa_avg']:.3f}s\n")
                f.write(f"   Range:    {result['ttfa_min']:.3f}s - {result['ttfa_max']:.3f}s\n")
                
                f.write(f"\n2. Total Inference Time\n")
                f.write(f"   Average:  {result['inference_time_avg']:.3f}s ±{result['inference_time_std']:.3f}s\n")
                
                f.write(f"\n3. Real-Time Factor (RTF)\n")
                f.write(f"   Average:  {result['rtf_avg']:.3f}x\n")
                f.write(f"   Range:    {result['rtf_min']:.3f}x - {result['rtf_max']:.3f}x\n")
                f.write(f"   Status:   {'✓ Faster than realtime' if result['rtf_avg'] < 1.0 else '✗ Slower than realtime'}\n")
                
                f.write(f"\n4. Audio Generation Rate\n")
                f.write(f"   {result['audio_seconds_per_second_avg']:.3f} seconds of audio per second\n")
                
                f.write(f"\n5. Resource Utilization\n")
                f.write(f"   CPU:         {result['cpu_avg']:.1f}% avg (peak: {result['cpu_max']:.1f}%)\n")
                if GPU_AVAILABLE and result['gpu_util_avg'] > 0:
                    f.write(f"   GPU Util:    {result['gpu_util_avg']:.1f}% avg (peak: {result['gpu_util_max']:.1f}%)\n")
                f.write(f"   GPU Memory:  {result['gpu_memory_avg_gb']:.2f}GB avg (peak: {result['gpu_memory_max_gb']:.2f}GB)\n")
                f.write(f"   RAM:         {result['ram_util_avg']:.1f}%\n")
                
                f.write(f"\n6. Audio Quality/Stability\n")
                f.write(f"   Status:      {'Issues detected' if result['has_audio_issues'] else '✓ Clean audio'}\n")
                f.write(f"   Clipping:    {result['clipping_avg']:.2f}%\n")
                f.write(f"   Max Silence: {result['max_silence_ms']:.0f}ms\n")
                f.write(f"   RMS Level:   {result['rms_level_avg']:.4f}\n")
                
                f.write("\n" + "="*70 + "\n\n")


if __name__ == "__main__":
    
    # --- MANUAL CONFIGURATION START ---
    TEST_NAME = "SINGLE_CLONE_1100W"
    TEXT_INPUT_PATH = "docs/benchmark-text-1100w.txt"
    REF_AUDIO_INPUT_PATH = "docs/voice_clone_ref.wav"
    NUM_RUNS = 3
    # --- MANUAL CONFIGURATION END ---
    
    # Initial setup
    print("\nStarting Comprehensive Chatterbox TTS Benchmark (Single Run Mode)...")
    
    try:
        # Step 1: Initialize the benchmark class (Model loading and warmup happens here)
        benchmark = ComprehensiveBenchmark(device="cuda")
        
        # Step 2: Run the single specified test
        benchmark.run_single_test(
            test_name=TEST_NAME,
            text_file_path=TEXT_INPUT_PATH,
            ref_audio_path=REF_AUDIO_INPUT_PATH,
            num_runs=NUM_RUNS
        )
        
        # Step 3: Save results
        benchmark.save_results()
        
        print("\n" + "="*70)
        print("BENCHMARK COMPLETE!")
        print("="*70)
        
    except FileNotFoundError as f:
        print(f"\n\n Error: {f}")
        print("Please ensure your 'docs' directory exists and contains the specified files.")
    except KeyboardInterrupt:
        print("\n\nBenchmark interrupted by user.")
    except Exception as e:
        print(f"\n\nError during benchmark: {e}")
        import traceback
        traceback.print_exc()