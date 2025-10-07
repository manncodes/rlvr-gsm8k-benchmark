#!/bin/bash
# Setup script for RLVR benchmark environment

echo "================================================"
echo "RLVR Benchmark Environment Setup"
echo "================================================"

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | grep -Po '(?<=Python )\d+\.\d+')
REQUIRED_VERSION="3.10"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    echo "Error: Python $REQUIRED_VERSION or higher is required (found $PYTHON_VERSION)"
    exit 1
fi

echo "✓ Python version check passed ($PYTHON_VERSION)"

# Check CUDA
if command -v nvidia-smi &> /dev/null; then
    echo "✓ CUDA available"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "Warning: CUDA not detected. Some frameworks may not work properly."
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA support
echo ""
echo "Installing PyTorch..."
CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d'.' -f1,2)

if [ "$CUDA_VERSION" = "12.1" ] || [ "$CUDA_VERSION" = "12.2" ]; then
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
elif [ "$CUDA_VERSION" = "11.8" ]; then
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
else
    echo "Installing CPU-only PyTorch (CUDA version $CUDA_VERSION not recognized)"
    pip install torch torchvision torchaudio
fi

# Install base requirements
echo ""
echo "Installing base requirements..."
pip install -r requirements.txt

# Install additional monitoring tools
pip install gpustat py-cpuinfo

# Create necessary directories if they don't exist
mkdir -p data results logs checkpoints

echo ""
echo "================================================"
echo "Base environment setup complete!"
echo "================================================"
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment: source venv/bin/activate"
echo "2. Install specific RLVR frameworks: bash scripts/install_frameworks.sh"
echo "3. Download GSM8K dataset: python scripts/download_gsm8k.py"
echo "4. Run benchmarks: python benchmarks/run_benchmark.py"