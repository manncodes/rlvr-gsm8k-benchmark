# RLVR Benchmarking Quick Start Guide

## 🚀 Quick Setup (5 minutes)

```bash
# 1. Complete setup (dependencies + frameworks + data)
make setup

# 2. Run a quick test to verify everything works
make test

# 3. Run your first benchmark
make benchmark-trl
```

## 📊 Running Benchmarks

### Test Individual Frameworks

```bash
# Test specific frameworks
make benchmark-trl      # HuggingFace TRL
make benchmark-verl     # ByteDance verl
make benchmark-openrlhf # OpenRLHF
```

### Run Complete Benchmark Suite

```bash
# Small models (1.5B - 8B parameters)
make benchmark

# Medium models (7B - 14B parameters)
make benchmark-medium

# Large models (70B+ parameters) - requires significant GPU resources
make benchmark-large
```

### Custom Configurations

```bash
# Run with specific model
python benchmarks/run_benchmark.py --framework trl --model "Qwen/Qwen2.5-7B"

# Use different algorithm
python benchmarks/run_benchmark.py --framework all --algorithm PPO

# Quick test mode (reduced epochs)
python benchmarks/run_benchmark.py --quick-test
```

## 🔍 Monitor Progress

### Real-time GPU Monitoring
```bash
# In a separate terminal
make monitor
```

### View Logs
```bash
# TensorBoard
tensorboard --logdir logs/tensorboard

# Check CSV logs
tail -f logs/csv/trl_metrics.csv
```

### Wandb Integration
Set your Wandb credentials:
```bash
wandb login
```

Then update `configs/benchmark_config.yaml`:
```yaml
experiment:
  logging:
    wandb:
      enabled: true
      entity: your-entity-name
```

## 📈 Results Analysis

### Generate Comparison Report
```bash
make report
```

Results are saved in:
- `results/benchmark_results_*.json` - Raw results
- `results/benchmark_results_*.csv` - Tabular format
- `results/comparison_report_*.md` - Markdown report

### Key Metrics Explained

- **time_to_60/70/80**: Time (seconds) to reach accuracy threshold
- **total_gpu_hours**: Total GPU compute time
- **peak_gpu_memory_gb**: Maximum GPU memory usage
- **samples_per_second**: Training throughput

## 🛠️ Troubleshooting

### CUDA Issues
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Check GPU info
nvidia-smi
```

### Memory Issues
For large models, enable quantization in config:
```yaml
frameworks:
  trl:
    use_quantization: true
    quantization_bits: 4
```

### Framework-Specific Issues

**TRL**: Requires `accelerate` configuration:
```bash
accelerate config
```

**verl**: Requires vLLM backend:
```bash
pip install vllm
```

**OpenRLHF**: May need DeepSpeed:
```bash
pip install deepspeed
```

## 🎯 Recommended Benchmark Order

1. **Start with TRL** - Most mature and well-documented
2. **Then verl** - High performance, active development
3. **OpenRLHF** - Proven at scale
4. **Remaining frameworks** - Based on your specific needs

## 📝 Configuration Customization

Edit `configs/benchmark_config.yaml` to:

- Change hyperparameters (learning rate, batch size, etc.)
- Modify accuracy targets
- Select different models
- Adjust resource limits
- Enable/disable logging backends

## 🔄 Resuming Failed Runs

```bash
python benchmarks/run_benchmark.py --framework trl --resume
```

## 🧹 Cleanup

```bash
# Remove all generated files
make clean

# Remove specific directories
rm -rf checkpoints/
rm -rf logs/
```

## 💡 Tips for Best Results

1. **Start Small**: Test with small models first
2. **Monitor Resources**: Keep `nvidia-smi` running
3. **Use Quick Test**: Validate setup before full runs
4. **Save Checkpoints**: Enable checkpointing for long runs
5. **Multiple Seeds**: Run 3x for statistical significance

## 📚 Further Documentation

- [Detailed Configuration Guide](docs/configuration.md)
- [Framework Integration Guide](docs/frameworks.md)
- [Custom Dataset Support](docs/datasets.md)
- [Results Interpretation](docs/results.md)

## 🤝 Support

For issues or questions:
1. Check the [troubleshooting section](#-troubleshooting)
2. Review framework-specific documentation
3. Open an issue with error logs and configuration