# Docker Setup and Usage Guide

This guide explains how to use Docker with the BDD100K YOLOv5s Object Detection project.

## Prerequisites

- Docker (version 20.10 or higher)
- Docker Compose (version 2.0 or higher)
- At least 8GB RAM available for Docker
- 10GB free disk space

## Quick Start

### 1. Build All Images

```bash
# Build all Docker images
./setup_docker.sh build
```

### 2. Run Inference

```bash
# Run inference with default parameters
./setup_docker.sh inference

# Run inference with custom parameters
./setup_docker.sh inference 500 0.6 0.3
```

### 3. Run Training

```bash
# Run training with default parameters
./setup_docker.sh training

# Run training with custom parameters
./setup_docker.sh training 5 8
```

### 4. Start Jupyter Notebook

```bash
# Start Jupyter on default port 8888
./setup_docker.sh jupyter

# Start Jupyter on custom port
./setup_docker.sh jupyter 9999
```

## Docker Images

The project includes multiple Docker images for different use cases:

### Production Image (`bdd100k-yolov5s:latest`)
- Optimized for inference
- Minimal dependencies
- Non-root user for security
- ~2GB size

### Training Image (`bdd100k-yolov5s:training`)
- Includes training dependencies
- TensorBoard and WandB support
- Data augmentation libraries
- ~3GB size

### Jupyter Image (`bdd100k-yolov5s:jupyter`)
- Interactive development environment
- Jupyter Lab and Notebook
- Visualization tools
- ~3.5GB size

### Development Image (`bdd100k-yolov5s:dev`)
- Full development environment
- All dependencies included
- Interactive shell access
- ~4GB size

## Manual Docker Commands

### Build Images

```bash
# Build production image
docker build --target production -t bdd100k-yolov5s:latest .

# Build training image
docker build --target training -t bdd100k-yolov5s:training .

# Build Jupyter image
docker build --target jupyter -t bdd100k-yolov5s:jupyter .

# Build development image
docker build --target development -t bdd100k-yolov5s:dev .
```

### Run Inference

```bash
docker run --rm \
  -v $(pwd)/bdd100k_images_100k:/app/bdd100k_images_100k:ro \
  -v $(pwd)/bdd100k_labels_release:/app/bdd100k_labels_release:ro \
  -v $(pwd)/pretrained_yolov5s:/app/pretrained_yolov5s:ro \
  -v $(pwd)/outputs:/app/outputs \
  -v $(pwd)/results_per_class_final:/app/results_per_class_final \
  bdd100k-yolov5s:latest \
  python inference.py \
    --input bdd100k_images_100k/bdd100k/images/100k/val \
    --output results_per_class_final \
    --max-images 1000 \
    --iou-threshold 0.5 \
    --conf 0.4
```

### Run Training

```bash
docker run --rm \
  -v $(pwd)/bdd100k_images_100k:/app/bdd100k_images_100k:ro \
  -v $(pwd)/bdd100k_labels_release:/app/bdd100k_labels_release:ro \
  -v $(pwd)/yolo_dataset:/app/yolo_dataset \
  -v $(pwd)/pretrained_yolov5s:/app/pretrained_yolov5s \
  bdd100k-yolov5s:training \
  bash -c "python prepare_training_data.py && python train_final.py --epochs 3 --batch-size 4"
```

### Start Jupyter Notebook

```bash
docker run --rm -p 8888:8888 \
  -v $(pwd):/app/workspace \
  -v $(pwd)/bdd100k_images_100k:/app/bdd100k_images_100k:ro \
  -v $(pwd)/bdd100k_labels_release:/app/bdd100k_labels_release:ro \
  -v $(pwd)/pretrained_yolov5s:/app/pretrained_yolov5s:ro \
  bdd100k-yolov5s:jupyter
```

## Docker Compose

### Using Docker Compose

```bash
# Run inference
docker-compose --profile inference up

# Run training
docker-compose --profile training up

# Run Jupyter notebook
docker-compose --profile jupyter up

# Run development environment
docker-compose --profile dev up

# Run multiple services
docker-compose --profile inference --profile jupyter up
```

### Stop Services

```bash
# Stop all services
docker-compose down

# Stop specific service
docker-compose stop inference
```

## Volume Mounts

The Docker setup uses volume mounts to access data and save results:

### Required Volumes

- `bdd100k_images_100k/` - BDD100K images dataset (read-only)
- `bdd100k_labels_release/` - BDD100K labels dataset (read-only)
- `pretrained_yolov5s/` - Pretrained model weights (read-only for inference, read-write for training)

### Output Volumes

- `outputs/` - General output files
- `results_per_class_final/` - Inference results
- `yolo_dataset/` - Training dataset (created during training)
- `pretrained_yolov5s/runs/` - Training outputs and model weights

## Environment Variables

You can customize the Docker environment using environment variables:

```bash
# Set Python environment
-e PYTHONUNBUFFERED=1

# Set Jupyter configuration
-e JUPYTER_ENABLE_LAB=yes

# Set CUDA device (if available)
-e CUDA_VISIBLE_DEVICES=0
```

## GPU Support

To use GPU acceleration, ensure you have NVIDIA Docker runtime installed:

```bash
# Install NVIDIA Docker runtime
# Follow instructions at: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html

# Run with GPU support
docker run --gpus all \
  -v $(pwd)/bdd100k_images_100k:/app/bdd100k_images_100k:ro \
  -v $(pwd)/bdd100k_labels_release:/app/bdd100k_labels_release:ro \
  -v $(pwd)/pretrained_yolov5s:/app/pretrained_yolov5s:ro \
  -v $(pwd)/outputs:/app/outputs \
  bdd100k-yolov5s:latest \
  python inference.py --device 0
```

## Troubleshooting

### Common Issues

1. **Out of Memory**
   ```bash
   # Increase Docker memory limit
   # In Docker Desktop: Settings > Resources > Memory
   ```

2. **Permission Denied**
   ```bash
   # Fix file permissions
   sudo chown -R $USER:$USER .
   ```

3. **Port Already in Use**
   ```bash
   # Use different port
   ./setup_docker.sh jupyter 9999
   ```

4. **Build Failures**
   ```bash
   # Clean build
   docker system prune -f
   ./setup_docker.sh build
   ```

### Debugging

```bash
# Check running containers
docker ps

# Check container logs
docker logs <container_name>

# Access container shell
docker exec -it <container_name> /bin/bash

# Check image details
docker inspect bdd100k-yolov5s:latest
```

## Performance Optimization

### For Inference
- Use production image for smaller size
- Mount only necessary volumes
- Use CPU optimization flags

### For Training
- Use training image with GPU support
- Increase Docker memory limit
- Use SSD storage for better I/O

### For Development
- Use development image for full environment
- Mount source code as volume for live editing
- Use Jupyter for interactive development

## Security Considerations

- Images run as non-root user
- Read-only mounts for data volumes
- No sensitive data in images
- Regular security updates recommended

## Cleanup

```bash
# Clean up Docker resources
./setup_docker.sh cleanup

# Or manually
docker-compose down
docker rmi bdd100k-yolov5s:latest bdd100k-yolov5s:training bdd100k-yolov5s:jupyter bdd100k-yolov5s:dev
docker system prune -f
```

## Support

For issues with Docker setup:

1. Check Docker and Docker Compose versions
2. Ensure sufficient disk space and memory
3. Verify volume mount paths
4. Check container logs for errors
5. Refer to Docker documentation

## Examples

### Complete Workflow

```bash
# 1. Build all images
./setup_docker.sh build

# 2. Prepare training data
docker run --rm \
  -v $(pwd)/bdd100k_images_100k:/app/bdd100k_images_100k:ro \
  -v $(pwd)/bdd100k_labels_release:/app/bdd100k_labels_release:ro \
  -v $(pwd)/yolo_dataset:/app/yolo_dataset \
  bdd100k-yolov5s:training \
  python prepare_training_data.py

# 3. Run training
./setup_docker.sh training 5 8

# 4. Run inference
./setup_docker.sh inference 1000 0.5 0.4

# 5. Start Jupyter for analysis
./setup_docker.sh jupyter
```

This Docker setup provides a complete, reproducible environment for the BDD100K YOLOv5s Object Detection project.
