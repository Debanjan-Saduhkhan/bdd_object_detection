# BDD100K YOLOv5s Object Detection - Dockerfile
# Multi-stage build for optimized production image

# Stage 1: Base image with Python and system dependencies
FROM python:3.9-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libglib2.0-0 \
    libgtk-3-0 \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    libatlas-base-dev \
    gfortran \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*

# Stage 2: Development environment
FROM base as development

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Create necessary directories
RUN mkdir -p /app/outputs /app/results_per_class_final /app/test_results

# Set permissions
RUN chmod +x /app/setup_environment.sh

# Stage 3: Production image
FROM development as production

# Remove development tools and unnecessary packages
RUN apt-get remove -y git wget && \
    apt-get autoremove -y && \
    apt-get clean

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash app && \
    chown -R app:app /app

# Switch to non-root user
USER app

# Set working directory
WORKDIR /app

# Expose port for Jupyter notebook (optional)
EXPOSE 8888

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import torch, cv2, numpy; print('Dependencies OK')" || exit 1

# Default command
CMD ["python", "inference.py", "--help"]

# Stage 4: Training image (includes additional training dependencies)
FROM production as training

# Switch back to root for installing additional packages
USER root

# Install additional training dependencies
RUN pip install --no-cache-dir \
    tensorboard \
    wandb \
    albumentations \
    imgaug

# Copy training scripts
COPY prepare_training_data.py .
COPY train_final.py .
COPY run_training.py .

# Set permissions for training scripts
RUN chmod +x prepare_training_data.py train_final.py run_training.py

# Switch back to app user
USER app

# Training command
CMD ["python", "train_final.py", "--help"]

# Stage 5: Jupyter notebook image
FROM development as jupyter

# Install Jupyter and additional packages
RUN pip install --no-cache-dir \
    jupyter \
    jupyterlab \
    ipywidgets \
    plotly

# Create Jupyter configuration
RUN jupyter notebook --generate-config && \
    echo "c.NotebookApp.ip = '0.0.0.0'" >> ~/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.port = 8888" >> ~/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.open_browser = False" >> ~/.jupyter/jupyter_notebook_config.py && \
    echo "c.NotebookApp.allow_root = True" >> ~/.jupyter/jupyter_notebook_config.py

# Expose Jupyter port
EXPOSE 8888

# Jupyter command
CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]

# Build instructions and usage examples
# =====================================
#
# Build production image:
# docker build --target production -t bdd100k-yolov5s:latest .
#
# Build training image:
# docker build --target training -t bdd100k-yolov5s:training .
#
# Build Jupyter image:
# docker build --target jupyter -t bdd100k-yolov5s:jupyter .
#
# Run inference:
# docker run -v $(pwd)/bdd100k_images_100k:/app/bdd100k_images_100k \
#            -v $(pwd)/bdd100k_labels_release:/app/bdd100k_labels_release \
#            -v $(pwd)/outputs:/app/outputs \
#            bdd100k-yolov5s:latest \
#            python inference.py --input bdd100k_images_100k/bdd100k/images/100k/val \
#                               --output outputs \
#                               --max-images 1000 \
#                               --iou-threshold 0.5 \
#                               --conf 0.4
#
# Run training:
# docker run -v $(pwd)/bdd100k_images_100k:/app/bdd100k_images_100k \
#            -v $(pwd)/bdd100k_labels_release:/app/bdd100k_labels_release \
#            -v $(pwd)/yolo_dataset:/app/yolo_dataset \
#            bdd100k-yolov5s:training \
#            python train_final.py --epochs 3 --batch-size 4
#
# Run Jupyter notebook:
# docker run -p 8888:8888 \
#            -v $(pwd):/app/workspace \
#            bdd100k-yolov5s:jupyter
