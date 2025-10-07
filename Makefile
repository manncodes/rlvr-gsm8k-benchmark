# RLVR Benchmark Makefile

.PHONY: help setup install-deps install-frameworks download-data test benchmark clean

# Default target
help:
	@echo "RLVR Benchmark Makefile Commands:"
	@echo "  make setup           - Complete setup (deps + frameworks + data)"
	@echo "  make install-deps    - Install base Python dependencies"
	@echo "  make install-frameworks - Install all RLVR frameworks"
	@echo "  make download-data   - Download and prepare GSM8K dataset"
	@echo "  make test           - Run quick test benchmark"
	@echo "  make benchmark      - Run full benchmark suite"
	@echo "  make benchmark-trl  - Run benchmark for TRL only"
	@echo "  make clean          - Clean generated files and caches"

# Complete setup
setup: install-deps install-frameworks download-data
	@echo "Setup complete! Run 'make test' for a quick test."

# Install base dependencies
install-deps:
	@echo "Setting up environment..."
	@bash scripts/setup_environment.sh

# Install RLVR frameworks
install-frameworks:
	@echo "Installing frameworks..."
	@bash scripts/install_frameworks.sh

# Download GSM8K dataset
download-data:
	@echo "Downloading GSM8K dataset..."
	@python scripts/download_gsm8k.py

# Quick test with reduced settings
test:
	@echo "Running quick test benchmark..."
	@python benchmarks/run_benchmark.py \
		--framework trl \
		--model-size small \
		--quick-test

# Run benchmark for specific framework
benchmark-trl:
	@python benchmarks/run_benchmark.py --framework trl --model-size small

benchmark-verl:
	@python benchmarks/run_benchmark.py --framework verl --model-size small

benchmark-openrlhf:
	@python benchmarks/run_benchmark.py --framework openrlhf --model-size small

# Full benchmark suite
benchmark:
	@echo "Running full benchmark suite..."
	@python benchmarks/run_benchmark.py --framework all --model-size small

benchmark-medium:
	@python benchmarks/run_benchmark.py --framework all --model-size medium

benchmark-large:
	@python benchmarks/run_benchmark.py --framework all --model-size large

# Clean generated files
clean:
	@echo "Cleaning generated files..."
	@rm -rf checkpoints/*
	@rm -rf logs/*
	@rm -rf results/*
	@rm -rf __pycache__
	@rm -rf src/__pycache__
	@rm -rf src/*/__pycache__
	@rm -rf .pytest_cache
	@find . -type f -name "*.pyc" -delete
	@echo "Clean complete!"

# Verify installation
verify:
	@echo "Verifying installation..."
	@python -c "import torch; print(f'PyTorch: {torch.__version__}')"
	@python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
	@python scripts/download_gsm8k.py --verify-only
	@echo "Verification complete!"

# Generate report from existing results
report:
	@python scripts/generate_report.py

# Monitor GPU usage during training
monitor:
	@watch -n 1 nvidia-smi