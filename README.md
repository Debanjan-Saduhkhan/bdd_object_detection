# BDD100K YOLOv5s Object Detection

A complete, object detection system using a pretrained YOLOv5s model specifically trained on the BDD100K dataset. This project provides end-to-end object detection capabilities for autonomous driving scenarios.


## Overview

This project implements object detection on the BDD100K dataset using a pretrained YOLOv5s model. It provides a complete pipeline for:

- **Object Detection**: 13 classes of traffic-related objects


### Key Features

- **Pretrained Model**: YOLOv5s specifically trained on BDD100K dataset
- **13 Object Classes**: Complete coverage of traffic scenarios

## Quick Start

### Prerequisites

- Python 3.7+ (tested with Python 3.9)
- 4GB+ RAM recommended
- 2GB+ disk space for dataset and models

### 1. Clone and Setup

```bash
# Clone the repository (if not already done)
git clone <repository-url>
cd assignment_data_bdd

# Quick setup - automated environment creation
./setup_environment.sh
```

### 2. Activate Environment

```bash
# Activate the virtual environment
source clean_env/bin/activate  # On Linux/Mac
# OR
clean_env\Scripts\activate     # On Windows
```

### 3. Run Inference

## Please make sure "bdd100k_images_100k/bdd100k/images/100k/val" containes the val images and "bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_val.json contains the labels" exist in the current folder

## Please make sure "pretrained_yolov5s" contains the pretrained relevant files from 
## "https://github.com/williamhyin/yolov5s_bdd100k"

```bash
# Test with sample images
source clean_env/bin/activate && python inference.py --input bdd100k_images_100k/bdd100k/images/100k/val --output results_per_class_final --max-images 1000 --iou-threshold 0.5 --conf 0.4
```

## Dataset Information

### BDD100K Dataset

The Berkeley DeepDrive 100K (BDD100K) dataset is a large-scale autonomous driving dataset containing:

- **100,000 images** with diverse driving scenarios
- **13 object classes** relevant to autonomous driving
- **High resolution**: 1280x720 pixels
- **Geographic diversity**: 6 US cities
- **Weather conditions**: Clear, cloudy, rainy, snowy
- **Time of day**: Day, dawn/dusk, night

### Supported Object Classes

| Class ID | Class Name | Description | Typical Count |
|----------|------------|-------------|---------------|
| 0 | person | Pedestrians | 15.4% |
| 1 | rider | Cyclists, motorcyclists | 10.5% |
| 2 | car | Cars | 24.7% |
| 3 | bus | Buses | 1.2% |
| 4 | truck | Trucks | 4.9% |
| 5 | bike | Bicycles | 8.0% |
| 6 | motor | Motorcycles | 2.5% |
| 7 | tl_green | Green traffic lights | 8.0% |
| 8 | tl_red | Red traffic lights | 4.9% |
| 9 | tl_yellow | Yellow traffic lights | 4.9% |
| 10 | tl_none | No traffic light | 2.5% |
| 11 | traffic sign | Traffic signs | 11.1% |
| 12 | train | Trains | 1.2% |


## Installation

### Automated Installation (Recommended)

```bash
# Run the setup script
./setup_environment.sh
```

### Manual Installation

#### Step 1: Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv clean_env

# Activate environment
source clean_env/bin/activate  # Linux/Mac
# OR
clean_env\Scripts\activate     # Windows
```

#### Step 2: Install Dependencies

```bash
# Install from requirements.txt
pip install -r requirements.txt

# OR install manually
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
```

#### Step 3: Verify Installation

```bash
# Test imports
python -c "import torch, cv2, numpy, pandas, matplotlib, seaborn; print('All dependencies installed successfully!')"

# Test inference script
python inference.py --help
```

## Training

### Quick Training Setup

This project includes a complete training pipeline for YOLOv5s on the BDD100K dataset. The training system is designed to work with minimal datasets for quick testing and development.

#### 1. Prepare Training Dataset

```bash
# Prepare a minimal dataset (10 images) for quick training
python prepare_training_data.py

# This will create:
# - yolo_dataset/train/images/ (8 images)
# - yolo_dataset/val/images/ (2 images)
# - yolo_dataset/train/labels/ (8 label files)
# - yolo_dataset/val/labels/ (2 label files)
# - yolo_dataset/dataset.yaml (configuration file)
```

#### 2. Run Training

```bash
# Basic training with minimal dataset
python train_final.py --epochs 3 --batch-size 4

# Training with custom parameters
python train_final.py --epochs 10 --batch-size 8 --img-size 640 --device cpu

# Training with GPU (if available)
python train_final.py --epochs 5 --batch-size 16 --device 0
```

#### 3. Training Output

After training, you'll find the results in:
```
pretrained_yolov5s/runs/evolution/weights/
├── best_yolov5s_bdd100k_final.pt    # Best model weights
└── last_yolov5s_bdd100k_final.pt    # Last epoch weights
```

### Training Configuration

#### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 3 | Number of training epochs |
| `--batch-size` | 4 | Batch size for training |
| `--img-size` | 640 | Input image size |
| `--device` | cpu | Device to use (cpu or gpu id) |

#### Dataset Configuration

The training uses a custom dataset configuration (`bdd100k_config.yaml`):

```yaml
# BDD100K Dataset Configuration
path: /absolute/path/to/yolo_dataset
train: /absolute/path/to/yolo_dataset/train/images
val: /absolute/path/to/yolo_dataset/val/images

# Classes
nc: 13
names: ['person', 'rider', 'car', 'bus', 'truck', 'bike', 'motor', 'tl_green', 'tl_red', 'tl_yellow', 'tl_none', 'traffic sign', 'train']
```

### Training Process

#### 1. Dataset Preparation

The `prepare_training_data.py` script:
- Selects 10 random images from BDD100K training set
- Converts BDD100K labels to YOLO format
- Splits into 8 training and 2 validation images
- Creates proper directory structure
- Generates dataset configuration file

#### 2. Model Training

The `train_final.py` script:
- Loads YOLOv5s architecture
- Uses pretrained weights as starting point
- Trains on the prepared dataset
- Saves best and last epoch weights
- Generates training logs and metrics

#### 3. Training Output

```
Epoch   gpu_mem      GIoU       obj       cls     total   targets  img_size
  0/2        0G    0.1421   0.08151    0.1326    0.3562       120       640
  1/2        0G     0.145   0.06949    0.1356    0.3501       156       640
  2/2        0G    0.1411   0.08267    0.1338    0.3575       111       640
```

### Custom Training

#### Using Your Own Dataset

1. **Prepare your dataset in YOLO format:**
   ```
   your_dataset/
   ├── train/
   │   ├── images/
   │   └── labels/
   ├── val/
   │   ├── images/
   │   └── labels/
   └── dataset.yaml
   ```

2. **Create dataset configuration:**
   ```yaml
   path: /path/to/your_dataset
   train: train/images
   val: val/images
   nc: 13  # number of classes
   names: ['class1', 'class2', ...]
   ```

3. **Run training:**
   ```bash
   python train_final.py --data your_dataset/dataset.yaml --epochs 10
   ```

#### Training with More Images

To train with more images, modify `prepare_training_data.py`:

```python
# Change num_images parameter
prepare_training_dataset(num_images=100)  # Use 100 images instead of 10
```

### Training Troubleshooting

#### Common Issues

1. **Out of Memory:**
   ```bash
   # Reduce batch size
   python train_final.py --batch-size 2
   ```

2. **Slow Training:**
   ```bash
   # Use GPU if available
   python train_final.py --device 0
   ```

3. **Dataset Not Found:**
   ```bash
   # Ensure dataset is prepared
   python prepare_training_data.py
   ```

#### Training Monitoring

The training process provides real-time feedback:
- Loss values (GIoU, obj, cls, total)
- Number of targets detected
- Training progress per epoch
- Final model weights location

### Using Trained Models

After training, use your custom model for inference:

```python
from inference import BDD100KInference

# Use your trained model
detector = BDD100KInference(model_path="pretrained_yolov5s/runs/evolution/weights/best_yolov5s_bdd100k_final.pt")

# Run inference
results = detector.run_inference("test_images/", "results/")
```



## Configuration

### Environment Variables

```bash
# Set device for inference
export DEVICE=cpu  # or cuda if available

# Set number of workers
export NUM_WORKERS=4

# Set image size
export IMG_SIZE=640
```

### Model Configuration

The model uses the following default settings:

- **Confidence Threshold**: 0.25
- **Input Size**: 640x640
- **Device**: CPU
- **Batch Size**: 1 (for inference)

### Custom Configuration

```python
# Modify inference parameters
detector = BDD100KInference()
results = detector.run_inference(
    input_path="images/",
    output_dir="results/",
    conf_threshold=0.5  # Higher confidence threshold
)
```

## Jupyter-notebook configuration

```bash
-- pip install ipykernel  
-- python -m ipykernel install --user --name=clean_env --display-name "Python (clean_env)"
-- jupyter notebook
```


## Troubleshooting

### Common Issues

#### 1. Module Import Errors

```bash
# Error: ModuleNotFoundError: No module named 'cv2'
# Solution: Reinstall opencv-python
pip uninstall opencv-python
pip install opencv-python==4.8.1.78
```

#### 2. NumPy Compatibility Issues

```bash
# Error: NumPy version conflicts
# Solution: Install compatible versions
pip install numpy<2.0.0 opencv-python<4.10.0
```

#### 3. Model Loading Errors

```bash
# Error: Model file not found
# Solution: Check model path
ls -la pretrained_yolov5s/weights/
```

#### 4. Memory Issues

```bash
# Error: Out of memory
# Solution: Process fewer images at once
python inference.py --input images/ --output results/ --conf 0.5
```

### Environment Issues

```bash
# Clean and recreate environment
rm -rf clean_env
python3 -m venv clean_env
source clean_env/bin/activate
pip install -r requirements.txt
```

### Performance Issues

```bash
# Check system resources
htop  # Linux/Mac
# OR
taskmgr  # Windows

# Monitor Python memory usage
python -c "import psutil; print(f'Memory: {psutil.virtual_memory().percent}%')"
```

## API Reference

### BDD100KInference Class

#### Constructor

```python
BDD100KInference(model_path="pretrained_yolov5s/weights/best_yolov5s_bdd_prew.pt")
```

**Parameters:**
- `model_path` (str): Path to the pretrained model weights

#### Methods

##### `load_model()`

Loads the pretrained YOLOv5s model.

**Returns:** None

##### `detect_objects(image_path, conf_threshold=0.25)`

Detects objects in a single image.

**Parameters:**
- `image_path` (str): Path to the input image
- `conf_threshold` (float): Confidence threshold for detections

**Returns:** List of detection dictionaries

##### `run_inference(input_path, output_dir="outputs", conf_threshold=0.25)`

Runs inference on images or directories.

**Parameters:**
- `input_path` (str): Path to image or directory
- `output_dir` (str): Output directory for results
- `conf_threshold` (float): Confidence threshold

**Returns:** List of result dictionaries

### Detection Dictionary Format

```python
{
    "class": str,           # Object class name
    "confidence": float,    # Detection confidence (0-1)
    "bbox": [int, int, int, int],  # Bounding box [x1, y1, x2, y2]
    "bbox_normalized": [float, float, float, float]  # Normalized coordinates
}
```

