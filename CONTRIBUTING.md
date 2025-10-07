# Contributing to RLVR GSM8K Benchmark

We welcome contributions to improve and expand this benchmarking framework!

## How to Contribute

### Adding a New Framework

1. Create a new file `benchmarks/benchmark_<framework>.py`
2. Implement the `run_<framework>_benchmark()` function following the TRL example
3. Update `benchmarks/run_benchmark.py` to import your runner
4. Add installation instructions to `scripts/install_frameworks.sh`
5. Document framework-specific configuration in the README

### Template for New Framework

```python
def run_<framework>_benchmark(
    model: str,
    config: Dict[str, Any],
    metrics_callback: Optional[Callable] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Run <framework> benchmark.

    Returns:
        Dictionary with keys:
        - final_accuracy: float
        - total_steps: int
        - num_parameters: int
        - time_to_60/70/80: Optional[float]
    """
    # Your implementation here
    pass
```

### Improving Existing Benchmarks

- Optimize hyperparameters in `configs/benchmark_config.yaml`
- Add new evaluation metrics in `src/evaluation/`
- Improve reward functions in `src/dataset/gsm8k_dataset.py`
- Enhance visualizations in `scripts/generate_report.py`

### Reporting Issues

Please include:
1. Framework and model being tested
2. Error messages and logs
3. System specifications (GPU, CUDA version, etc.)
4. Configuration used

### Code Style

- Use Black for Python formatting
- Add type hints where possible
- Document functions with docstrings
- Keep line length under 100 characters

### Testing

Before submitting:
```bash
# Run quick test
make test

# Check formatting
black --check .
flake8 .
```

### Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-framework`)
3. Commit your changes with descriptive messages
4. Push to your fork
5. Open a Pull Request with details about your changes

## Questions?

Open an issue for discussion or clarification!