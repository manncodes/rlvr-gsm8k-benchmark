"""
Unified Benchmark Runner for RLVR Libraries on GSM8K
"""

import os
import time
import json
import yaml
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional, Callable
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import wandb
from datetime import datetime
import traceback
import psutil
import GPUtil


@dataclass
class BenchmarkResult:
    """Container for benchmark results."""
    framework: str
    model: str
    algorithm: str

    # Accuracy metrics
    final_accuracy: float
    time_to_60: Optional[float]
    time_to_70: Optional[float]
    time_to_80: Optional[float]

    # Resource metrics
    total_training_time: float
    total_gpu_hours: float
    peak_gpu_memory_gb: float
    avg_gpu_utilization: float

    # Training metrics
    total_steps: int
    samples_per_second: float

    # Additional info
    num_parameters: int
    convergence_step: Optional[int]
    error_message: Optional[str] = None
    timestamp: str = ""

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


class BenchmarkRunner:
    """Unified benchmark runner for all RLVR frameworks."""

    def __init__(self, config_path: str):
        """
        Initialize benchmark runner.

        Args:
            config_path: Path to benchmark configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.results_dir = Path(self.config['output']['results_dir'])
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.checkpoints_dir = Path(self.config['output']['checkpoint_dir'])
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        self.logs_dir = Path(self.config['output']['log_dir'])
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        # Initialize tracking
        self.results: List[BenchmarkResult] = []
        self.current_metrics = {}

        # Setup logging
        self._setup_logging()

    def _setup_logging(self):
        """Setup logging backends."""
        if self.config['experiment']['logging']['wandb']['enabled']:
            wandb.init(
                project=self.config['experiment']['logging']['wandb']['project'],
                entity=self.config['experiment']['logging']['wandb']['entity'],
                config=self.config
            )

    def _get_gpu_metrics(self) -> Dict[str, float]:
        """Get current GPU metrics."""
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                return {
                    'memory_used_gb': sum(gpu.memoryUsed / 1024 for gpu in gpus),
                    'memory_total_gb': sum(gpu.memoryTotal / 1024 for gpu in gpus),
                    'gpu_utilization': np.mean([gpu.load * 100 for gpu in gpus])
                }
        except:
            pass
        return {'memory_used_gb': 0, 'memory_total_gb': 0, 'gpu_utilization': 0}

    def _get_cpu_metrics(self) -> Dict[str, float]:
        """Get current CPU metrics."""
        return {
            'cpu_percent': psutil.cpu_percent(interval=1),
            'memory_gb': psutil.virtual_memory().used / (1024**3),
            'memory_percent': psutil.virtual_memory().percent
        }

    def track_metrics(
        self,
        step: int,
        metrics: Dict[str, float],
        framework: str
    ):
        """
        Track metrics during training.

        Args:
            step: Current training step
            metrics: Dictionary of metrics to track
            framework: Framework being tested
        """
        # Add system metrics
        metrics.update(self._get_gpu_metrics())
        metrics.update(self._get_cpu_metrics())
        metrics['step'] = step
        metrics['framework'] = framework
        metrics['timestamp'] = time.time()

        # Update current metrics
        self.current_metrics.update(metrics)

        # Log to wandb if enabled
        if self.config['experiment']['logging']['wandb']['enabled']:
            wandb.log(metrics, step=step)

        # Save to CSV if enabled
        if self.config['experiment']['logging']['csv']['enabled']:
            csv_path = self.logs_dir / f"{framework}_metrics.csv"
            df = pd.DataFrame([metrics])
            if csv_path.exists():
                df.to_csv(csv_path, mode='a', header=False, index=False)
            else:
                df.to_csv(csv_path, index=False)

    def check_accuracy_targets(
        self,
        current_accuracy: float,
        start_time: float,
        framework: str
    ) -> Dict[str, Optional[float]]:
        """
        Check if accuracy targets are reached.

        Args:
            current_accuracy: Current model accuracy
            start_time: Training start time
            framework: Framework being tested

        Returns:
            Dictionary of time to reach each target
        """
        targets = self.config['benchmarking']['accuracy_targets']
        time_to_targets = {}

        for target in targets:
            key = f"time_to_{int(target * 100)}"

            # Check if we've already recorded this target
            if key not in self.current_metrics.get('targets_reached', {}):
                if current_accuracy >= target:
                    elapsed = time.time() - start_time
                    time_to_targets[key] = elapsed
                    print(f"[{framework}] Reached {target*100}% accuracy in {elapsed:.2f}s")

                    # Store for future reference
                    if 'targets_reached' not in self.current_metrics:
                        self.current_metrics['targets_reached'] = {}
                    self.current_metrics['targets_reached'][key] = elapsed
            else:
                time_to_targets[key] = self.current_metrics['targets_reached'][key]

        return time_to_targets

    def run_benchmark(
        self,
        framework: str,
        model: str,
        train_fn: Callable,
        **kwargs
    ) -> BenchmarkResult:
        """
        Run benchmark for a specific framework.

        Args:
            framework: Name of the framework
            model: Model name/path
            train_fn: Training function for the framework
            **kwargs: Additional arguments for training function

        Returns:
            BenchmarkResult object
        """
        print(f"\n{'='*60}")
        print(f"Running benchmark for {framework} with {model}")
        print(f"{'='*60}")

        # Reset metrics
        self.current_metrics = {}
        start_time = time.time()
        peak_memory = 0
        gpu_utilization_samples = []

        try:
            # Get initial metrics
            initial_metrics = self._get_gpu_metrics()

            # Run training with monitoring
            result = train_fn(
                model=model,
                config=self.config,
                metrics_callback=lambda step, metrics: self.track_metrics(step, metrics, framework),
                **kwargs
            )

            # Extract results
            final_accuracy = result.get('final_accuracy', 0.0)
            total_steps = result.get('total_steps', 0)

            # Check accuracy targets
            targets = self.check_accuracy_targets(final_accuracy, start_time, framework)

            # Calculate resource metrics
            total_time = time.time() - start_time
            num_gpus = torch.cuda.device_count()
            total_gpu_hours = (total_time / 3600) * num_gpus

            # Get peak memory from tracked metrics
            if hasattr(self, 'current_metrics') and 'memory_used_gb' in self.current_metrics:
                peak_memory = self.current_metrics.get('peak_memory',
                                                      self.current_metrics['memory_used_gb'])

            # Calculate average GPU utilization
            if gpu_utilization_samples:
                avg_gpu_util = np.mean(gpu_utilization_samples)
            else:
                avg_gpu_util = 0.0

            # Calculate samples per second
            samples_per_second = (total_steps * self.config['training']['batch_size']) / total_time

            # Create result object
            benchmark_result = BenchmarkResult(
                framework=framework,
                model=model,
                algorithm=self.config['training']['algorithm'],
                final_accuracy=final_accuracy,
                time_to_60=targets.get('time_to_60'),
                time_to_70=targets.get('time_to_70'),
                time_to_80=targets.get('time_to_80'),
                total_training_time=total_time,
                total_gpu_hours=total_gpu_hours,
                peak_gpu_memory_gb=peak_memory,
                avg_gpu_utilization=avg_gpu_util,
                total_steps=total_steps,
                samples_per_second=samples_per_second,
                num_parameters=result.get('num_parameters', 0),
                convergence_step=result.get('convergence_step'),
                timestamp=datetime.now().isoformat()
            )

            print(f"\n[{framework}] Benchmark completed successfully!")
            print(f"Final accuracy: {final_accuracy:.2%}")
            print(f"Training time: {total_time:.2f}s")
            print(f"GPU hours: {total_gpu_hours:.2f}")

        except Exception as e:
            print(f"\n[{framework}] Benchmark failed with error: {str(e)}")
            traceback.print_exc()

            # Create error result
            benchmark_result = BenchmarkResult(
                framework=framework,
                model=model,
                algorithm=self.config['training']['algorithm'],
                final_accuracy=0.0,
                time_to_60=None,
                time_to_70=None,
                time_to_80=None,
                total_training_time=time.time() - start_time,
                total_gpu_hours=0.0,
                peak_gpu_memory_gb=0.0,
                avg_gpu_utilization=0.0,
                total_steps=0,
                samples_per_second=0.0,
                num_parameters=0,
                convergence_step=None,
                error_message=str(e),
                timestamp=datetime.now().isoformat()
            )

        # Save result
        self.results.append(benchmark_result)
        self._save_results()

        return benchmark_result

    def _save_results(self):
        """Save benchmark results to disk."""
        # Save as JSON
        json_path = self.results_dir / f"benchmark_results_{datetime.now():%Y%m%d_%H%M%S}.json"
        with open(json_path, 'w') as f:
            json.dump([r.to_dict() for r in self.results], f, indent=2)

        # Save as CSV
        csv_path = self.results_dir / f"benchmark_results_{datetime.now():%Y%m%d_%H%M%S}.csv"
        df = pd.DataFrame([r.to_dict() for r in self.results])
        df.to_csv(csv_path, index=False)

        print(f"\nResults saved to:")
        print(f"  - {json_path}")
        print(f"  - {csv_path}")

    def generate_comparison_report(self):
        """Generate comparison report of all benchmarks."""
        if not self.results:
            print("No results to compare")
            return

        # Create comparison dataframe
        df = pd.DataFrame([r.to_dict() for r in self.results])

        # Sort by time to 70% accuracy
        df = df.sort_values('time_to_70', na_position='last')

        # Generate markdown report
        report = []
        report.append("# RLVR Framework Benchmark Results\n")
        report.append(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n")

        report.append("\n## Summary\n")
        report.append(f"- Total frameworks tested: {len(df)}")
        report.append(f"- Best framework (time to 70%): {df.iloc[0]['framework'] if not df.empty else 'N/A'}")
        report.append(f"- Best accuracy achieved: {df['final_accuracy'].max():.2%}")

        report.append("\n## Detailed Results\n")

        # Key metrics table
        report.append("\n### Accuracy Achievement Times\n")
        cols = ['framework', 'model', 'time_to_60', 'time_to_70', 'time_to_80', 'final_accuracy']
        report.append(df[cols].to_markdown(index=False))

        report.append("\n### Resource Usage\n")
        cols = ['framework', 'total_gpu_hours', 'peak_gpu_memory_gb', 'samples_per_second']
        report.append(df[cols].to_markdown(index=False))

        # Save report
        report_path = self.results_dir / f"comparison_report_{datetime.now():%Y%m%d_%H%M%S}.md"
        with open(report_path, 'w') as f:
            f.write('\n'.join(report))

        print(f"\nComparison report saved to: {report_path}")

        return df

    def run_all_benchmarks(
        self,
        frameworks: List[str],
        models: List[str],
        framework_runners: Dict[str, Callable]
    ):
        """
        Run benchmarks for all framework-model combinations.

        Args:
            frameworks: List of framework names
            models: List of model names
            framework_runners: Dictionary mapping framework names to runner functions
        """
        total_runs = len(frameworks) * len(models)
        current_run = 0

        print(f"\nStarting benchmark suite: {total_runs} total runs")

        for framework in frameworks:
            if framework not in framework_runners:
                print(f"Warning: No runner found for {framework}, skipping")
                continue

            for model in models:
                current_run += 1
                print(f"\n[{current_run}/{total_runs}] {framework} + {model}")

                # Run benchmark with retries
                for attempt in range(self.config.get('benchmarking', {}).get('num_runs', 1)):
                    if attempt > 0:
                        print(f"  Attempt {attempt + 1}/{self.config['benchmarking']['num_runs']}")

                    result = self.run_benchmark(
                        framework=framework,
                        model=model,
                        train_fn=framework_runners[framework]
                    )

                    if result.error_message is None:
                        break

                    time.sleep(10)  # Brief pause between retries

        # Generate final comparison report
        self.generate_comparison_report()

        print("\n" + "="*60)
        print("BENCHMARK SUITE COMPLETED")
        print("="*60)