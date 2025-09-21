#!/usr/bin/env python3
"""
Prepare Training Data for YOLOv5s BDD100K Training

This script prepares a subset of the BDD100K dataset for training on 10 images.
It creates the necessary directory structure and copies 10 images with their labels.

Usage:
    python prepare_training_data.py
"""

import os
import shutil
import json
import random
from pathlib import Path

def prepare_training_dataset(num_images=10):
    """
    Prepare a subset of the BDD100K dataset for training.
    
    Args:
        num_images: Number of images to use for training (default: 10)
    """
    print(f"Preparing training dataset with {num_images} images...")
    
    # Define paths
    base_dir = Path.cwd()
    yolo_dataset_dir = base_dir / "yolo_dataset"
    bdd_images_dir = base_dir / "bdd100k_images_100k/bdd100k/images/100k/train"
    bdd_labels_file = base_dir / "bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json"
    
    # Create YOLO dataset directory structure
    train_images_dir = yolo_dataset_dir / "train/images"
    train_labels_dir = yolo_dataset_dir / "train/labels"
    val_images_dir = yolo_dataset_dir / "val/images"
    val_labels_dir = yolo_dataset_dir / "val/labels"
    
    # Clear existing images to prevent caching of old data
    print("Clearing existing dataset...")
    for dir_path in [train_images_dir, train_labels_dir, val_images_dir, val_labels_dir]:
        if dir_path.exists():
            shutil.rmtree(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"Created/cleared directory: {dir_path}")
    
    # Load ground truth labels
    if not bdd_labels_file.exists():
        print(f"Error: Labels file not found at {bdd_labels_file}")
        return False
    
    with open(bdd_labels_file, 'r') as f:
        labels_data = json.load(f)
    
    print(f"Loaded {len(labels_data)} labeled images from BDD100K")
    
    # Filter images that have labels
    images_with_labels = []
    for item in labels_data:
        if item.get('labels'):  # Only include images with labels
            images_with_labels.append(item)
    
    print(f"Found {len(images_with_labels)} images with labels")
    
    if len(images_with_labels) < num_images:
        print(f"Warning: Only {len(images_with_labels)} images available, using all of them")
        num_images = len(images_with_labels)
    
    # Randomly select images
    selected_images = random.sample(images_with_labels, num_images)
    print(f"Selected {len(selected_images)} images for training")
    
    # Split into train and val (80% train, 20% val)
    train_count = int(num_images * 0.8)
    train_images = selected_images[:train_count]
    val_images = selected_images[train_count:]
    
    print(f"Training images: {len(train_images)}")
    print(f"Validation images: {len(val_images)}")
    
    # Process training images
    process_images(train_images, bdd_images_dir, train_images_dir, train_labels_dir)
    
    # Process validation images
    process_images(val_images, bdd_images_dir, val_images_dir, val_labels_dir)
    
    # Create dataset configuration file
    create_dataset_config(yolo_dataset_dir)
    
    print("\nDataset preparation completed successfully!")
    print(f"Final dataset contains:")
    print(f"  - Training images: {len(list(train_images_dir.glob('*.jpg')))}")
    print(f"  - Validation images: {len(list(val_images_dir.glob('*.jpg')))}")
    print(f"  - Total images: {len(list(train_images_dir.glob('*.jpg'))) + len(list(val_images_dir.glob('*.jpg')))}")
    return True

def process_images(image_list, source_images_dir, target_images_dir, target_labels_dir):
    """
    Process a list of images and their labels.
    
    Args:
        image_list: List of image data from BDD100K labels
        source_images_dir: Source directory for images
        target_images_dir: Target directory for images
        target_labels_dir: Target directory for labels
    """
    for item in image_list:
        image_name = item['name']
        
        # Copy image
        source_image_path = source_images_dir / image_name
        target_image_path = target_images_dir / image_name
        
        if source_image_path.exists():
            shutil.copy2(source_image_path, target_image_path)
            print(f"Copied image: {image_name}")
        else:
            print(f"Warning: Image not found: {source_image_path}")
            continue
        
        # Create YOLO format label file
        label_name = image_name.replace('.jpg', '.txt')
        label_path = target_labels_dir / label_name
        
        # Convert BDD100K labels to YOLO format
        yolo_labels = convert_to_yolo_format(item['labels'])
        
        # Write YOLO labels
        with open(label_path, 'w') as f:
            for label in yolo_labels:
                f.write(f"{label}\n")
        
        print(f"Created label: {label_name}")

def convert_to_yolo_format(bdd_labels):
    """
    Convert BDD100K labels to YOLO format.
    
    Args:
        bdd_labels: List of BDD100K label dictionaries
        
    Returns:
        List of YOLO format label strings
    """
    # BDD100K class mapping to YOLO format
    class_mapping = {
        'person': 0,
        'rider': 1,
        'car': 2,
        'bus': 3,
        'truck': 4,
        'bike': 5,
        'motor': 6,
        'tl_green': 7,
        'tl_red': 8,
        'tl_yellow': 9,
        'tl_none': 10,
        'traffic sign': 11,
        'train': 12
    }
    
    yolo_labels = []
    
    for label in bdd_labels:
        if 'box2d' in label:
            category = label['category']
            if category in class_mapping:
                class_id = class_mapping[category]
                bbox = label['box2d']
                
                # Convert to YOLO format (normalized center coordinates)
                x1, y1, x2, y2 = bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']
                
                # Assuming image size (you might want to get actual image dimensions)
                img_width, img_height = 1280, 720  # Typical BDD100K image size
                
                # Calculate center and dimensions
                center_x = (x1 + x2) / 2 / img_width
                center_y = (y1 + y2) / 2 / img_height
                width = (x2 - x1) / img_width
                height = (y2 - y1) / img_height
                
                # YOLO format: class_id center_x center_y width height
                yolo_label = f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"
                yolo_labels.append(yolo_label)
    
    return yolo_labels

def create_dataset_config(dataset_dir):
    """Create dataset configuration file."""
    config_content = f"""# BDD100K Dataset Configuration for YOLOv5s Training
path: {dataset_dir.absolute()}  # dataset root dir
train: train/images  # train images (relative to 'path')
val: val/images  # val images (relative to 'path')

# Classes
nc: 13  # number of classes
names: ['person', 'rider', 'car', 'bus', 'truck', 'bike', 'motor', 'tl_green', 'tl_red', 'tl_yellow', 'tl_none', 'traffic sign', 'train']  # class names
"""
    
    config_path = dataset_dir / "dataset.yaml"
    with open(config_path, 'w') as f:
        f.write(config_content)
    
    print(f"Created dataset configuration: {config_path}")

def main():
    """Main function."""
    print("="*60)
    print("BDD100K Dataset Preparation for YOLOv5s Training")
    print("="*60)
    
    try:
        success = prepare_training_dataset(num_images=10)
        
        if success:
            print("\n" + "="*60)
            print("DATASET PREPARATION COMPLETED!")
            print("="*60)
            print("Next steps:")
            print("1. Run: python train_custom.py")
            print("2. Check the generated dataset in yolo_dataset/")
            print("="*60)
        else:
            print("\nDataset preparation failed!")
            return 1
            
    except Exception as e:
        print(f"Error during dataset preparation: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())


