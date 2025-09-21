#!/bin/bash

# BDD100K Dataset Conversion Script
# This script converts the BDD100K dataset to YOLO format

echo "BDD100K to YOLO Dataset Converter"
echo "=================================="

# Check if required directories exist
if [ ! -d "bdd100k_labels_release" ]; then
    echo "Error: bdd100k_labels_release directory not found!"
    echo "Please ensure the BDD100K labels are in the correct location."
    exit 1
fi

if [ ! -d "bdd100k_images_100k" ]; then
    echo "Error: bdd100k_images_100k directory not found!"
    echo "Please ensure the BDD100K images are in the correct location."
    exit 1
fi

# Activate environment if it exists
if [ -d "clean_env" ]; then
    echo "Activating virtual environment..."
    source clean_env/bin/activate
fi

# Run the conversion
echo "Starting dataset conversion..."
python data_converter.py \
    --labels bdd100k_labels_release/bdd100k/labels \
    --images bdd100k_images_100k/bdd100k/images/100k \
    --output yolo_dataset \
    --train-limit 5000 \
    --val-limit 1000 \
    --test-limit 1000 \
    --use-default-dims

echo ""
echo "Dataset conversion complete!"
echo "YOLO dataset created in: yolo_dataset/"
echo ""
echo "Directory structure:"
echo "yolo_dataset/"
echo "├── train/"
echo "│   ├── images/     (5,000 training images)"
echo "│   └── labels/     (5,000 training labels)"
echo "├── val/"
echo "│   ├── images/     (1,000 validation images)"
echo "│   └── labels/     (1,000 validation labels)"
echo "├── test/"
echo "│   ├── images/     (1,000 test images)"
echo "│   └── labels/     (1,000 test labels)"
echo "├── classes.txt     (class names)"
echo "└── dataset.yaml    (dataset configuration)"
