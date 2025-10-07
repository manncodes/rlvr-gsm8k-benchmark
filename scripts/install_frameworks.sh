#!/bin/bash
# Install all RLVR/RLHF frameworks for benchmarking

echo "================================================"
echo "Installing RLVR/RLHF Frameworks"
echo "================================================"

# Ensure virtual environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    if [ -d "venv" ]; then
        source venv/bin/activate
    else
        echo "Error: Virtual environment not found. Run setup_environment.sh first."
        exit 1
    fi
fi

# Function to install and test a framework
install_framework() {
    local name=$1
    local install_cmd=$2
    local test_import=$3

    echo ""
    echo "----------------------------------------"
    echo "Installing $name..."
    echo "----------------------------------------"

    eval $install_cmd

    if [ $? -eq 0 ]; then
        echo "Testing import..."
        python -c "import $test_import" 2>/dev/null
        if [ $? -eq 0 ]; then
            echo "✓ $name installed successfully"
            return 0
        else
            echo "⚠ $name installed but import test failed"
            return 1
        fi
    else
        echo "✗ Failed to install $name"
        return 1
    fi
}

# Track installation status
declare -A INSTALL_STATUS

# 1. TRL (HuggingFace)
install_framework "TRL" \
    "pip install trl peft accelerate" \
    "trl"
INSTALL_STATUS["TRL"]=$?

# 2. verl (ByteDance)
install_framework "verl" \
    "pip install verl" \
    "verl"
INSTALL_STATUS["verl"]=$?

# 3. openRLHF
install_framework "openRLHF" \
    "git clone https://github.com/OpenRLHF/OpenRLHF.git frameworks/openrlhf && cd frameworks/openrlhf && pip install -e . && cd ../.." \
    "openrlhf"
INSTALL_STATUS["openRLHF"]=$?

# 4. prime-rl (Prime Intellect)
echo ""
echo "----------------------------------------"
echo "Installing prime-rl..."
echo "----------------------------------------"
if [ ! -d "frameworks/prime-rl" ]; then
    curl -sSL https://raw.githubusercontent.com/PrimeIntellect-ai/prime-rl/main/scripts/install.sh | bash -s -- --path frameworks/prime-rl
fi
INSTALL_STATUS["prime-rl"]=$?

# 5. ROLL (Alibaba)
install_framework "ROLL" \
    "git clone https://github.com/alibaba/ROLL.git frameworks/roll && cd frameworks/roll && pip install -e . && cd ../.." \
    "roll"
INSTALL_STATUS["ROLL"]=$?

# 6. Nemo-RL (NVIDIA)
# Note: NeMo has complex dependencies, might need manual installation
echo ""
echo "----------------------------------------"
echo "Installing Nemo-RL..."
echo "----------------------------------------"
pip install nemo-toolkit[all] 2>/dev/null || echo "⚠ Nemo-RL requires manual installation"
INSTALL_STATUS["Nemo-RL"]=1

# 7. AReaL (Ant Research)
install_framework "AReaL" \
    "git clone https://github.com/AntreasAntoniou/AReaL.git frameworks/areal && cd frameworks/areal && pip install -e . && cd ../.." \
    "areal"
INSTALL_STATUS["AReaL"]=$?

# 8. SkyRL (UC Berkeley)
# Note: SkyRL depends on OpenHands and verl
echo ""
echo "----------------------------------------"
echo "Installing SkyRL..."
echo "----------------------------------------"
if [ ! -d "frameworks/skyrl" ]; then
    git clone https://github.com/berkeley-skyrl/skyrl.git frameworks/skyrl
    cd frameworks/skyrl
    pip install -e .
    cd ../..
fi
INSTALL_STATUS["SkyRL"]=$?

# 9. open-instruct (Allen AI)
install_framework "open-instruct" \
    "git clone https://github.com/allenai/open-instruct.git frameworks/open-instruct && cd frameworks/open-instruct && pip install -e . && cd ../.." \
    "open_instruct"
INSTALL_STATUS["open-instruct"]=$?

# 10. ART (OpenPipe)
install_framework "ART" \
    "pip install art-openpipe" \
    "art"
INSTALL_STATUS["ART"]=$?

# 11. slime (Zhipu AI) - Note: May not be publicly available
echo ""
echo "----------------------------------------"
echo "Checking for slime..."
echo "----------------------------------------"
echo "⚠ slime framework may not be publicly available yet"
INSTALL_STATUS["slime"]=1

# Summary
echo ""
echo "================================================"
echo "Installation Summary"
echo "================================================"

SUCCESS_COUNT=0
FAILED_COUNT=0

for framework in "${!INSTALL_STATUS[@]}"; do
    if [ ${INSTALL_STATUS[$framework]} -eq 0 ]; then
        echo "✓ $framework: Successfully installed"
        ((SUCCESS_COUNT++))
    else
        echo "✗ $framework: Failed or requires manual installation"
        ((FAILED_COUNT++))
    fi
done

echo ""
echo "Total: $SUCCESS_COUNT successful, $FAILED_COUNT failed/manual"

# Install additional common dependencies
echo ""
echo "Installing additional dependencies..."
pip install einops scipy sentencepiece protobuf

echo ""
echo "================================================"
echo "Framework installation complete!"
echo "================================================"
echo ""
echo "Note: Some frameworks may require additional setup:"
echo "  - Nemo-RL: Requires NVIDIA NGC account and manual setup"
echo "  - slime: May not be publicly available"
echo "  - SkyRL: Requires OpenHands environment setup"
echo ""
echo "Next step: Download GSM8K dataset with:"
echo "  python scripts/download_gsm8k.py"