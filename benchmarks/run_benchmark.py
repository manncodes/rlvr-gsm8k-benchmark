#!/usr/bin/env python3
"""
Main benchmark runner for all RLVR frameworks on GSM8K
"""

import os
import sys
import yaml
import argparse
from pathlib import Path
from typing import Dict, Callable

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.evaluation.benchmark_runner import BenchmarkRunner


def get_framework_runners() -> Dict[str, Callable]:
    """Get all available framework runner functions."""
    runners = {}

    # TRL
    try:
        from benchmark_trl import run_trl_benchmark
        runners['trl'] = run_trl_benchmark
        print("✓ TRL runner loaded")
    except ImportError as e:
        print(f"✗ TRL runner not available: {e}")

    # verl
    try:
        from benchmark_verl import run_verl_benchmark
        runners['verl'] = run_verl_benchmark
        print("✓ verl runner loaded")
    except ImportError:
        print("✗ verl runner not available")

    # openRLHF
    try:
        from benchmark_openrlhf import run_openrlhf_benchmark
        runners['openrlhf'] = run_openrlhf_benchmark
        print("✓ openRLHF runner loaded")
    except ImportError:
        print("✗ openRLHF runner not available")

    # ROLL
    try:
        from benchmark_roll import run_roll_benchmark
        runners['roll'] = run_roll_benchmark
        print("✓ ROLL runner loaded")
    except ImportError:
        print("✗ ROLL runner not available")

    # Nemo-RL
    try:
        from benchmark_nemo import run_nemo_benchmark
        runners['nemo-rl'] = run_nemo_benchmark
        print("✓ Nemo-RL runner loaded")
    except ImportError:
        print("✗ Nemo-RL runner not available")

    # prime-rl
    try:
        from benchmark_prime import run_prime_benchmark
        runners['prime-rl'] = run_prime_benchmark
        print("✓ prime-rl runner loaded")
    except ImportError:
        print("✗ prime-rl runner not available")

    # AReaL
    try:
        from benchmark_areal import run_areal_benchmark
        runners['areal'] = run_areal_benchmark
        print("✓ AReaL runner loaded")
    except ImportError:
        print("✗ AReaL runner not available")

    # SkyRL
    try:
        from benchmark_skyrl import run_skyrl_benchmark
        runners['skyrl'] = run_skyrl_benchmark
        print("✓ SkyRL runner loaded")
    except ImportError:
        print("✗ SkyRL runner not available")

    # open-instruct
    try:
        from benchmark_openinstruct import run_openinstruct_benchmark
        runners['open-instruct'] = run_openinstruct_benchmark
        print("✓ open-instruct runner loaded")
    except ImportError:
        print("✗ open-instruct runner not available")

    # ART
    try:
        from benchmark_art import run_art_benchmark
        runners['art'] = run_art_benchmark
        print("✓ ART runner loaded")
    except ImportError:
        print("✗ ART runner not available")

    return runners


def main():
    parser = argparse.ArgumentParser(description="Run RLVR framework benchmarks on GSM8K")

    parser.add_argument(
        "--config",
        default="configs/benchmark_config.yaml",
        help="Path to benchmark configuration file"
    )
    parser.add_argument(
        "--framework",
        choices=['all', 'trl', 'verl', 'openrlhf', 'roll', 'nemo-rl', 'prime-rl',
                'areal', 'skyrl', 'open-instruct', 'art'],
        default='all',
        help="Framework to benchmark (or 'all' for all frameworks)"
    )
    parser.add_argument(
        "--model",
        help="Model to use (overrides config)",
        default=None
    )
    parser.add_argument(
        "--model-size",
        choices=['small', 'medium', 'large'],
        default='small',
        help="Model size category to use"
    )
    parser.add_argument(
        "--algorithm",
        choices=['GRPO', 'PPO', 'REINFORCE++', 'DPO'],
        default=None,
        help="RL algorithm to use (overrides config)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configuration without running benchmark"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from previous checkpoint if available"
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Run quick test with reduced epochs"
    )

    args = parser.parse_args()

    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Override configuration with command-line arguments
    if args.algorithm:
        config['training']['algorithm'] = args.algorithm

    if args.quick_test:
        config['training']['num_epochs'] = 1
        config['benchmarking']['eval_steps'] = 10
        config['benchmarking']['accuracy_targets'] = [0.3, 0.4, 0.5]
        print("Running in quick test mode (reduced epochs and targets)")

    # Select models based on size
    if args.model:
        models = [args.model]
    else:
        models = config['models'][args.model_size]

    print(f"\nBenchmark Configuration:")
    print(f"  Config file: {args.config}")
    print(f"  Framework(s): {args.framework}")
    print(f"  Model(s): {', '.join(models)}")
    print(f"  Algorithm: {config['training']['algorithm']}")
    print(f"  Target accuracies: {config['benchmarking']['accuracy_targets']}")

    if args.dry_run:
        print("\nDry run mode - exiting without running benchmarks")
        return

    # Get available framework runners
    print("\nLoading framework runners...")
    framework_runners = get_framework_runners()

    if not framework_runners:
        print("\nError: No framework runners available!")
        print("Please install at least one framework using:")
        print("  bash scripts/install_frameworks.sh")
        return

    # Select frameworks to run
    if args.framework == 'all':
        frameworks = list(framework_runners.keys())
    else:
        if args.framework not in framework_runners:
            print(f"\nError: Framework '{args.framework}' not available")
            print(f"Available frameworks: {', '.join(framework_runners.keys())}")
            return
        frameworks = [args.framework]

    print(f"\nFrameworks to benchmark: {', '.join(frameworks)}")
    print(f"Models to test: {', '.join(models)}")

    # Verify GSM8K dataset is downloaded
    data_dir = Path(config['output']['results_dir']).parent / 'data'
    if not (data_dir / 'dataset_info.json').exists():
        print("\nError: GSM8K dataset not found!")
        print("Please download it first:")
        print("  python scripts/download_gsm8k.py")
        return

    print("\n" + "="*60)
    print("Starting Benchmark Suite")
    print("="*60)

    # Create benchmark runner
    runner = BenchmarkRunner(args.config)

    # Run benchmarks
    runner.run_all_benchmarks(
        frameworks=frameworks,
        models=models,
        framework_runners=framework_runners
    )

    print("\n" + "="*60)
    print("Benchmark Complete!")
    print("="*60)

    # Display summary
    df = runner.generate_comparison_report()
    if df is not None and not df.empty:
        print("\nTop 3 performers (by time to 70% accuracy):")
        top_performers = df.nsmallest(3, 'time_to_70', keep='all')[
            ['framework', 'model', 'time_to_70', 'final_accuracy']
        ]
        print(top_performers.to_string(index=False))

        print(f"\nFull results saved to: {runner.results_dir}")


if __name__ == "__main__":
    main()