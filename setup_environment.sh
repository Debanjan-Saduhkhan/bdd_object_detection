#!/bin/bash

# BDD100K Object Detection - Environment Setup Script
# This script sets up the environment and installs dependencies

echo "BDD100K Object Detection - Environment Setup"
echo "============================================="

# Check if Python 3 is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed or not in PATH"
    exit 1
fi

# Check if clean_env already exists
if [ -d "clean_env" ]; then
    echo "Environment 'clean_env' already exists."
    read -p "Do you want to recreate it? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing environment..."
        rm -rf clean_env
    else
        echo "Using existing environment..."
        source clean_env/bin/activate
        echo "Updating dependencies..."
        pip install -r requirements.txt --upgrade
        echo "Setup complete! Environment is ready."
        exit 0
    fi
fi

# Create virtual environment
echo "Creating virtual environment 'clean_env'..."
python3 -m venv clean_env

# Activate environment
echo "Activating environment..."
source clean_env/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies from requirements.txt..."
if pip install -r requirements.txt; then
    echo "Dependencies installed successfully!"
else
    echo "Warning: Some dependencies failed to install from requirements.txt"
    echo "Trying manual installation..."
    
    # Manual installation as fallback
    pip install torch>=1.9.0,<2.0.0
    pip install torchvision>=0.10.0,<0.15.0
    pip install opencv-python>=4.5.0,<4.10.0
    pip install Pillow>=8.0.0
    pip install numpy>=1.21.0,<2.0.0
    pip install pandas>=1.3.0
    pip install matplotlib>=3.3.0
    pip install seaborn>=0.11.0
    pip install tqdm>=4.60.0
    pip install PyYAML>=5.4.0
    pip install scipy>=1.7.0
fi

# Verify installation
echo "Verifying installation..."
python3 -c "import torch, cv2, numpy, pandas, matplotlib, seaborn; print('All core dependencies imported successfully!')"

echo ""
echo "Setup complete! Environment is ready."
echo "To activate the environment in the future, run:"
echo "source clean_env/bin/activate"
echo ""
echo "To run inference, use:"
echo "python inference.py --input path/to/images --output results/"
