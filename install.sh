#!/bin/bash

# CCTV Installation Script
# This script automates the installation process for the CCTV system using a virtual environment

echo "🚀 Installing CCTV - Real-Time Object Detection System"
echo "====================================================="

# Check if Python 3.8+ is installed
python_version=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" = "$required_version" ]; then
    echo "✅ Python $python_version detected (>= $required_version required)"
else
    echo "❌ Python $python_version detected, but $required_version+ is required"
    echo "Please install Python 3.8 or higher and try again"
    exit 1
fi

# Check if venv module is available
if ! python3 -c "import venv" 2>/dev/null; then
    echo "❌ Python venv module not found. Please install python3-venv and try again"
    exit 1
fi

# Create virtual environment
echo "🔧 Creating virtual environment..."
python3 -m venv venv

if [ $? -eq 0 ]; then
    echo "✅ Virtual environment created successfully"
else
    echo "❌ Failed to create virtual environment"
    exit 1
fi

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source venv/bin/activate

if [ $? -eq 0 ]; then
    echo "✅ Virtual environment activated"
else
    echo "❌ Failed to activate virtual environment"
    exit 1
fi

# Upgrade pip in virtual environment
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install dependencies in virtual environment
echo "📦 Installing Python dependencies in virtual environment..."
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✅ Dependencies installed successfully"
else
    echo "❌ Failed to install dependencies"
    exit 1
fi

# Download YOLO model
echo "🤖 Downloading YOLO11n model..."
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

if [ $? -eq 0 ]; then
    echo "✅ YOLO model downloaded successfully"
else
    echo "⚠️  YOLO model download failed, but you can still run the system"
fi

# Check for CUDA support
echo "🔍 Checking for CUDA support..."
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# Make the main script executable
chmod +x cctv.py

echo ""
echo "🎉 Installation completed successfully!"
echo ""
echo "📋 Usage Instructions:"
echo "====================="
echo ""
echo "🔌 To activate the virtual environment:"
echo "  source venv/bin/activate"
echo ""
echo "🚀 Quick start (with venv activated):"
echo "  python cctv.py                    # Basic camera usage"
echo "  python cctv.py --fps 60          # High-performance mode"
echo "  python cctv.py --video input.mp4 # Process video file"
echo ""
echo "❌ To deactivate the virtual environment:"
echo "  deactivate"
echo ""
echo "For more options, run: python cctv.py --help"
echo ""
echo "📖 Read the README.md file for detailed documentation"
echo ""
echo "💡 Tip: You can create an alias for easier access:"
echo "  echo 'alias cctv=\"source venv/bin/activate && python cctv.py\"' >> ~/.bashrc"
echo "  source ~/.bashrc"
echo "  # Then just run: cctv" 