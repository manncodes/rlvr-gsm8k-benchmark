# RLVR Libraries Benchmark on GSM8K

This project benchmarks 11+ state-of-the-art RLVR/RLHF libraries on the GSM8K mathematical reasoning dataset to determine which framework achieves target accuracy fastest.

## Frameworks Under Test

1. **verl** (ByteDance) - HybridFlow-based flexible RL training
2. **TRL** (HuggingFace) - Transformers ecosystem integrated
3. **slime** (Zhipu AI) - Large-scale models with async training
4. **prime-rl** (Prime Intellect) - 1000+ GPU scalable framework
5. **ROLL** (Alibaba) - Ray-based multi-role distributed
6. **Nemo-RL** (NVIDIA) - DTensor/Megatron backends
7. **AReaL** (Ant Group) - Fully asynchronous agentic RL
8. **SkyRL** (UC Berkeley) - Multi-turn task optimization
9. **open-instruct** (Allen AI) - Unified instruction finetuning
10. **ART** (OpenPipe) - Ergonomic GRPO integration
11. **openRLHF** - ZeRO-3 memory-efficient training

## Benchmark Metrics

- **Primary**: Time to reach 60%, 70%, 80% accuracy on GSM8K test set
- **Secondary**: GPU hours consumed, memory usage, training stability
- **Tertiary**: Ease of setup, documentation quality, extensibility

## Project Structure

```
rl/
├── benchmarks/        # Individual framework benchmark implementations
├── configs/           # Unified configuration files
├── data/             # GSM8K dataset and preprocessed versions
├── results/          # Benchmark results and comparisons
├── scripts/          # Automation and setup scripts
├── src/
│   ├── dataset/      # Dataset loading and preprocessing
│   ├── evaluation/   # GSM8K evaluation metrics
│   ├── frameworks/   # Framework-specific adapters
│   └── utils/        # Shared utilities
├── logs/             # Training logs
├── checkpoints/      # Model checkpoints
└── docs/             # Additional documentation
```

## Quick Start

```bash
# 1. Install base dependencies
bash scripts/setup_environment.sh

# 2. Download GSM8K dataset
python scripts/download_gsm8k.py

# 3. Run benchmark for a specific framework
python benchmarks/run_benchmark.py --framework trl --model qwen2.5-1.5b

# 4. Run full comparison
bash scripts/run_all_benchmarks.sh

# 5. Generate report
python scripts/generate_report.py
```

## Requirements

- Python 3.10+
- CUDA 11.8 or 12.1
- PyTorch 2.0+
- 4-8 GPUs (A100/H100 recommended)
- 256GB+ RAM
- 2TB+ NVMe SSD

## Results

See [results/comparison_report.md](results/comparison_report.md) for latest benchmark results.

## Contributing

Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

MIT