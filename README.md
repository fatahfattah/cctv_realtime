# CCTV - Real-Time Object Detection System

A high-performance, real-time CCTV system with AI-powered object detection using YOLO11. Built for maximum performance targeting 60 FPS with multi-threading support, GPU acceleration, and professional CCTV-style interface.

![CCTV Demo](https://img.shields.io/badge/Status-Active-brightgreen)
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![YOLO](https://img.shields.io/badge/YOLO-11-orange)
![FPS](https://img.shields.io/badge/Target-60%20FPS-red)

## 🚀 Features

- **Ultra-High Performance**: Optimized for 60 FPS real-time processing
- **Multi-Threading**: Separate detection and rendering threads for maximum efficiency
- **GPU Acceleration**: CUDA support for faster inference
- **Professional Interface**: CCTV-style overlay with timestamps, FPS counter, and logo support
- **Dual Model Support**: Run multiple YOLO models simultaneously
- **Recording & Screenshots**: Built-in video recording and screenshot capabilities
- **Cross-Platform**: Works on Windows, macOS, and Linux
- **Vertical Mode**: Support for vertical camera orientations
- **Scanline Effect**: Optional CRT-style scanline overlay
- **Audio Preservation**: Maintains original audio when processing video files

## 📋 Requirements

### System Requirements
- Python 3.8 or higher
- OpenCV 4.5+
- CUDA-compatible GPU (optional, for acceleration)
- Webcam or video file input

### Python Dependencies
```
opencv-python>=4.5.0
ultralytics>=8.0.0
numpy>=1.21.0
Pillow>=8.0.0
deep-translator>=1.5.0
imageio-ffmpeg>=0.4.0
```

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/cctv_realtime.git
cd cctv_realtime
```

### 2. Install Dependencies

#### Option A: Using Virtual Environment (Recommended)
```bash
# Run the automated installation script
./install.sh
```

#### Option B: Manual Installation
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Download YOLO Model
The system uses YOLO11n by default for maximum speed. Download it automatically:
```bash
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

### 4. Optional: Download Custom Models
Place additional YOLO models in the project directory for dual-model detection.

## 🎯 Quick Start

### Basic Camera Usage
```bash
# With virtual environment activated
python cctv.py
```

### High-Performance Mode (60 FPS)
```bash
python cctv.py --fps 60 --detection-interval 5
```

### Video File Processing
```bash
python cctv.py --video input.mp4 --record
```

### Custom Camera Settings
```bash
python cctv.py --camera 1 --camera-width 1920 --camera-height 1080
```

## 🎮 Controls

| Key | Action |
|-----|--------|
| `q` | Quit application |
| `s` | Take screenshot |
| `r` | Start/stop recording |
| `d` | Toggle detection on/off |

## 🔧 Virtual Environment Management

### Activating the Virtual Environment
```bash
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Deactivating the Virtual Environment
```bash
deactivate
```

### Creating an Alias for Easy Access
```bash
# Add to your shell profile (~/.bashrc, ~/.zshrc, etc.)
echo 'alias cctv="source venv/bin/activate && python cctv.py"' >> ~/.bashrc
source ~/.bashrc

# Then simply run:
cctv
```

## ⚙️ Advanced Usage

### Command Line Options

```bash
python cctv.py [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--camera` | Camera device ID | 0 |
| `--video` | Video file path | None |
| `--fps` | Target FPS | 60 |
| `--record` | Start recording | False |
| `--output` | Output video file | Auto-generated |
| `--model` | YOLO model path | yolo11n.pt |
| `--no-threading` | Disable multi-threading | False |
| `--detection-interval` | Frames between detections | 5 |
| `--logo` | Logo image path | logo.png |
| `--enable-scanlines` | Enable CRT scanlines | False |
| `--camera-width` | Camera width | Screen width |
| `--camera-height` | Camera height | Screen height |
| `--extra-model` | Additional YOLO model | None |
| `--vertical` | Vertical mode (90° rotation) | False |

### Performance Optimization

#### For Maximum Speed:
```bash
python cctv.py --model yolo11n.pt --detection-interval 10 --no-threading
```

#### For Maximum Accuracy:
```bash
python cctv.py --model yolo11s.pt --detection-interval 1
```

#### Dual Model Detection:
```bash
python cctv.py --model yolo11n.pt --extra-model custom_model.pt
```

### GPU Acceleration
The system automatically detects and uses CUDA if available. For optimal performance:
- Install CUDA toolkit
- Install PyTorch with CUDA support
- Ensure GPU drivers are up to date

## 🎨 Customization

### Logo Overlay
Place a `logo.png` file in the project directory for automatic overlay.

### Font Customization
Place a `font.ttf` file in the project directory for custom text rendering.

### Scanline Effect
Enable retro CRT-style scanlines:
```bash
python cctv.py --enable-scanlines
```

## 🔧 Technical Details

### Architecture
- **Multi-threaded Design**: Separate detection and rendering threads
- **Queue-based Communication**: Thread-safe frame and detection queues
- **Dynamic Resolution**: Automatic screen resolution detection and adaptation
- **Error Recovery**: Automatic camera reconnection on failures

### Detection Pipeline
1. **Frame Capture**: High-speed camera/video input
2. **Preprocessing**: Resolution scaling for optimal inference
3. **Object Detection**: YOLO11 inference with confidence filtering
4. **Post-processing**: Bounding box scaling and label assignment
5. **Rendering**: Overlay detection results with CCTV-style interface

### Memory Management
- **Frame Buffering**: Limited queue sizes to prevent memory overflow
- **Model Optimization**: Efficient model loading and inference
- **Resource Cleanup**: Proper cleanup of OpenCV resources

## 🐛 Troubleshooting

### Common Issues

#### Camera Not Detected
```bash
# List available cameras
python -c "import cv2; print([i for i in range(10) if cv2.VideoCapture(i).isOpened()])"
```

#### Low FPS
- Reduce detection interval: `--detection-interval 10`
- Use smaller model: `--model yolo11n.pt`
- Disable threading: `--no-threading`

#### GPU Not Used
- Verify CUDA installation: `python -c "import torch; print(torch.cuda.is_available())"`
- Install PyTorch with CUDA: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`

#### Recording Issues
- Ensure sufficient disk space
- Check file permissions for output directory
- Use absolute paths for output files

### Log Files
Check `cctv.log` for detailed error messages and performance metrics.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -am 'Add feature'`
4. Push to branch: `git push origin feature-name`
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLO11
- [OpenCV](https://opencv.org/) for computer vision capabilities
- [PyTorch](https://pytorch.org/) for deep learning framework

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/cctv_realtime/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/cctv_realtime/discussions)

---