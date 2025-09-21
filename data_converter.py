#!/usr/bin/env python3
"""
BDD100K to YOLO Format Converter

This script converts BDD100K dataset labels from JSON format to YOLO format.
It processes the BDD100K labels and creates the necessary directory structure
and label files for YOLO training and inference.

Key Functions:
- Converts bounding box coordinates from BDD100K format to YOLO format
- Creates proper directory structure for YOLO training
- Generates class mapping and configuration files
- Handles image copying and label file creation
"""

# Standard library imports for file operations and data processing
import json          # For reading/writing JSON files (BDD100K labels are in JSON format)
import os            # For operating system interface functions
import shutil        # For high-level file operations (copying files)
from pathlib import Path  # For cross-platform path handling
import argparse      # For command-line argument parsing
from typing import Dict, List, Tuple, Optional  # For type hints to improve code readability
import random        # For random sampling when limiting dataset size

class BDD100KConverter:
    """
    Main class for converting BDD100K dataset to YOLO format.
    
    This class handles the complete conversion process including:
    - Bounding box coordinate transformation
    - Directory structure creation
    - Label file generation
    - Image copying and organization
    """
    
    def __init__(self):
        """
        Initialize the converter with BDD100K class mappings and default settings.
        
        The class mapping defines how BDD100K object classes are mapped to YOLO class IDs.
        YOLO requires numeric class IDs starting from 0, while BDD100K uses string names.
        """
        # BDD100K class names mapped to YOLO class IDs (0-12)
        # This mapping is crucial for maintaining consistency between datasets
        self.class_mapping = {
            'person': 0,        # Pedestrians walking
            'rider': 1,         # People on bicycles/motorcycles
            'car': 2,           # Passenger cars
            'bus': 3,           # Buses and large vehicles
            'truck': 4,         # Trucks and delivery vehicles
            'bike': 5,          # Bicycles (without riders)
            'motor': 6,         # Motorcycles (without riders)
            'tl_green': 7,      # Green traffic lights
            'tl_red': 8,        # Red traffic lights
            'tl_yellow': 9,     # Yellow traffic lights
            'tl_none': 10,      # Traffic lights that are off/not visible
            'traffic sign': 11, # Road signs and traffic signs
            'train': 12         # Trains and railway vehicles
        }
        
        # Create reverse mapping: class ID -> class name
        # This is useful for debugging and verification
        self.id_to_class = {v: k for k, v in self.class_mapping.items()}
        
        # BDD100K dataset uses standard image dimensions
        # These are used for coordinate normalization
        self.default_width = 1280   # Standard BDD100K image width
        self.default_height = 720   # Standard BDD100K image height
    
    def convert_bbox(self, bbox: Dict, img_width: int, img_height: int) -> Tuple[float, float, float, float]:
        """
        Convert BDD100K bounding box format to YOLO format.
        
        BDD100K Format: (x1, y1, x2, y2) - top-left and bottom-right corners
        YOLO Format: (center_x, center_y, width, height) - normalized coordinates
        
        Args:
            bbox: Dictionary containing BDD100K bbox with keys 'x1', 'y1', 'x2', 'y2'
            img_width: Width of the image in pixels
            img_height: Height of the image in pixels
            
        Returns:
            Tuple of (center_x, center_y, width, height) in normalized coordinates (0-1)
        """
        # Extract corner coordinates from BDD100K format
        x1, y1, x2, y2 = bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']
        
        # Calculate center point of the bounding box
        # Center is the midpoint between top-left and bottom-right corners
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        
        # Calculate width and height of the bounding box
        width = x2 - x1
        height = y2 - y1
        
        # Normalize coordinates to range [0, 1] by dividing by image dimensions
        # This makes the coordinates scale-invariant and required by YOLO
        center_x /= img_width
        center_y /= img_height
        width /= img_width
        height /= img_height
        
        return center_x, center_y, width, height
    
    def process_labels(self, labels_data: List[Dict], img_width: int, img_height: int) -> List[str]:
        """
        Process all labels for a single image and convert them to YOLO format.
        
        This method takes the raw BDD100K label data for one image and converts
        each object annotation to YOLO format, filtering out unsupported classes.
        
        Args:
            labels_data: List of dictionaries containing BDD100K label information
            img_width: Width of the image in pixels
            img_height: Height of the image in pixels
            
        Returns:
            List of strings, each representing one object in YOLO format:
            "class_id center_x center_y width height"
        """
        yolo_labels = []  # Store converted labels for this image
        
        # Process each object annotation in the image
        for label in labels_data:
            # Extract class name from the label data
            # BDD100K uses 'category' field for object class
            class_name = label.get('category', '')
            
            # Skip if this class is not in our supported mapping
            # This filters out any classes we don't want to train on
            if class_name not in self.class_mapping:
                continue  # Skip unsupported classes
            
            # Convert class name to numeric ID required by YOLO
            class_id = self.class_mapping[class_name]
            
            # Extract bounding box information
            # BDD100K stores bbox in 'box2d' field with x1, y1, x2, y2 format
            bbox = label.get('box2d', {})
            if not bbox:  # Skip if no bounding box data
                continue
            
            # Convert bounding box from BDD100K format to YOLO format
            center_x, center_y, width, height = self.convert_bbox(bbox, img_width, img_height)
            
            # Create YOLO format line: "class_id center_x center_y width height"
            # Using 6 decimal places for precision
            yolo_line = f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"
            yolo_labels.append(yolo_line)
        
        return yolo_labels
    
    def create_dataset_structure(self, output_dir: Path):
        """
        Create the standard YOLO dataset directory structure.
        
        YOLO expects a specific folder structure:
        dataset/
        ├── train/
        │   ├── images/    # Training images
        │   └── labels/    # Training labels (.txt files)
        ├── val/
        │   ├── images/    # Validation images
        │   └── labels/    # Validation labels
        └── test/
            ├── images/    # Test images
            └── labels/    # Test labels
        """
        # Create training split directories
        (output_dir / 'train' / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / 'train' / 'labels').mkdir(parents=True, exist_ok=True)
        
        # Create validation split directories
        (output_dir / 'val' / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / 'val' / 'labels').mkdir(parents=True, exist_ok=True)
        
        # Create test split directories
        (output_dir / 'test' / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / 'test' / 'labels').mkdir(parents=True, exist_ok=True)
        
        print(f"Created dataset structure in {output_dir}")
    
    def create_classes_file(self, output_dir: Path):
        """
        Create classes.txt file containing all class names.
        
        This file is used by YOLO to map class IDs back to class names
        for visualization and debugging purposes.
        """
        classes_file = output_dir / 'classes.txt'
        with open(classes_file, 'w') as f:
            # Write each class name on a separate line
            for class_name in self.class_mapping.keys():
                f.write(f"{class_name}\n")
        print(f"Created classes.txt with {len(self.class_mapping)} classes")
    
    def create_dataset_yaml(self, output_dir: Path):
        """
        Create dataset.yaml configuration file for YOLO training.
        
        This file tells YOLO where to find the training data and what classes to use.
        It's essential for YOLO training and evaluation.
        """
        # Create YAML content with dataset paths and class information
        yaml_content = f"""# BDD100K Dataset Configuration
train: {output_dir}/train/images
val: {output_dir}/val/images
test: {output_dir}/test/images

# Number of classes
nc: {len(self.class_mapping)}

# Class names
names: {list(self.class_mapping.keys())}
"""
        
        # Write the YAML configuration file
        yaml_file = output_dir / 'dataset.yaml'
        with open(yaml_file, 'w') as f:
            f.write(yaml_content)
        print(f"Created dataset.yaml configuration file")
    
    def copy_images(self, source_dir: Path, dest_dir: Path, image_files: List[str], split_name: str):
        """
        Copy image files from source to destination directory.
        
        This method efficiently copies all image files for a specific dataset split
        (train/val/test) while providing progress updates.
        
        Args:
            source_dir: Source directory containing the images
            dest_dir: Destination directory where images will be copied
            image_files: List of image filenames to copy
            split_name: Name of the dataset split (for progress reporting)
        """
        print(f"Copying {len(image_files)} images for {split_name}...")
        
        # Process each image file
        for i, img_file in enumerate(image_files):
            # Show progress every 100 images to avoid cluttering output
            if i % 100 == 0:
                print(f"  Progress: {i}/{len(image_files)}")
            
            # Construct source and destination paths
            src_path = source_dir / img_file
            dst_path = dest_dir / img_file
            
            # Copy the image if it exists, otherwise report warning
            if src_path.exists():
                # Use shutil.copy2 to preserve metadata (timestamps, permissions)
                shutil.copy2(src_path, dst_path)
            else:
                print(f"Warning: Image not found: {src_path}")
    
    def convert_dataset(self, 
                       labels_dir: str,
                       images_dir: str,
                       output_dir: str,
                       train_limit: int = 5000,
                       val_limit: int = 1000,
                       test_limit: int = 1000,
                       use_default_dims: bool = True):
        """
        Main method to convert the entire BDD100K dataset to YOLO format.
        
        This is the primary function that orchestrates the complete conversion process:
        1. Creates YOLO directory structure
        2. Processes each dataset split (train/val/test)
        3. Converts labels from JSON to YOLO format
        4. Copies images to appropriate directories
        5. Generates configuration files
        
        Args:
            labels_dir: Path to BDD100K labels directory containing JSON files
            images_dir: Path to BDD100K images directory with train/val/test subdirs
            output_dir: Path where YOLO dataset will be created
            train_limit: Maximum number of training images to process (0 = all)
            val_limit: Maximum number of validation images to process (0 = all)
            test_limit: Maximum number of test images to process (0 = all)
            use_default_dims: Use standard BDD100K dimensions (1280x720) for speed
        """
        print("BDD100K to YOLO Dataset Converter")
        print("=" * 40)
        
        # Convert string paths to Path objects for easier manipulation
        labels_dir = Path(labels_dir)
        images_dir = Path(images_dir)
        output_dir = Path(output_dir)
        
        # Step 1: Create the required YOLO directory structure
        self.create_dataset_structure(output_dir)
        self.create_classes_file(output_dir)
        self.create_dataset_yaml(output_dir)
        
        # Step 2: Process each dataset split (train, validation, test)
        splits = ['train', 'val', 'test']  # Dataset splits to process
        limits = [train_limit, val_limit, test_limit]  # Corresponding limits
        
        # Initialize counters for final summary
        total_images = 0
        total_labels = 0
        
        # Process each split sequentially
        for split, limit in zip(splits, limits):
            print(f"\nProcessing {split} split...")
            
            # Step 3: Load the JSON labels file for this split
            labels_file = labels_dir / f"bdd100k_labels_images_{split}.json"
            if not labels_file.exists():
                print(f"Warning: Labels file not found: {labels_file}")
                continue  # Skip this split if labels don't exist
            
            # Load and parse the JSON labels file
            with open(labels_file, 'r') as f:
                labels_data = json.load(f)
            
            print(f"Loaded {len(labels_data)} label entries")
            
            # Step 4: Apply dataset size limits if specified
            if limit and len(labels_data) > limit:
                # Randomly sample the specified number of images
                labels_data = random.sample(labels_data, limit)
                print(f"Limited to {limit} images")
            
            # Step 5: Process each image and its labels
            processed_count = 0  # Successfully processed images
            skipped_count = 0    # Images that couldn't be processed
            
            for i, item in enumerate(labels_data):
                # Show progress every 100 images to track conversion progress
                if i % 100 == 0:
                    print(f"  Progress: {i}/{len(labels_data)}")
                
                # Extract image filename from the label data
                img_name = item['name']
                img_path = images_dir / split / img_name
                
                # Verify that the image file actually exists
                if not img_path.exists():
                    print(f"Warning: Image not found: {img_path}")
                    skipped_count += 1
                    continue  # Skip this image if file doesn't exist
                
                # Determine image dimensions for coordinate normalization
                if use_default_dims:
                    # Use standard BDD100K dimensions for speed
                    img_width, img_height = self.default_width, self.default_height
                else:
                    # In a full implementation, you would load the image to get actual dimensions
                    # For now, we use default dimensions to avoid the overhead of image loading
                    img_width, img_height = self.default_width, self.default_height
                
                # Step 6: Convert labels from BDD100K format to YOLO format
                labels = item.get('labels', [])  # Get list of object annotations
                yolo_labels = self.process_labels(labels, img_width, img_height)
                
                # Step 7: Create corresponding label file
                label_name = img_name.replace('.jpg', '.txt')  # Change extension
                
                # Save YOLO format labels to file
                label_file = output_dir / split / 'labels' / label_name
                with open(label_file, 'w') as f:
                    f.write('\n'.join(yolo_labels))  # One object per line
                
                # Step 8: Copy the image to the YOLO dataset structure
                dest_img_path = output_dir / split / 'images' / img_name
                shutil.copy2(img_path, dest_img_path)  # Preserve metadata
                
                # Update counters
                processed_count += 1
                total_labels += len(yolo_labels)  # Count total object annotations
            
            # Report progress for this split
            print(f"Processed {processed_count} images, skipped {skipped_count}")
            total_images += processed_count
        
        # Step 9: Print final conversion summary
        print(f"\nConversion Complete!")
        print(f"Total images processed: {total_images}")
        print(f"Total labels created: {total_labels}")
        print(f"Output directory: {output_dir}")
        print(f"Classes: {list(self.class_mapping.keys())}")

def main():
    """
    Main function for command-line usage of the BDD100K to YOLO converter.
    
    This function handles command-line arguments and orchestrates the conversion process.
    It can be called directly from the terminal or imported as a module.
    """
    # Create argument parser for command-line interface
    parser = argparse.ArgumentParser(description='Convert BDD100K dataset to YOLO format')
    
    # Define required arguments
    parser.add_argument('--labels', required=True, 
                       help='Path to BDD100K labels directory containing JSON files')
    parser.add_argument('--images', required=True, 
                       help='Path to BDD100K images directory with train/val/test subdirectories')
    parser.add_argument('--output', required=True, 
                       help='Output directory where YOLO dataset will be created')
    
    # Define optional arguments with defaults
    parser.add_argument('--train-limit', type=int, default=5000, 
                       help='Maximum number of training images to process (0 = all)')
    parser.add_argument('--val-limit', type=int, default=1000, 
                       help='Maximum number of validation images to process (0 = all)')
    parser.add_argument('--test-limit', type=int, default=1000, 
                       help='Maximum number of test images to process (0 = all)')
    parser.add_argument('--use-default-dims', action='store_true', default=True,
                       help='Use default BDD100K image dimensions (1280x720) for speed')
    
    # Parse command-line arguments
    args = parser.parse_args()
    
    # Create an instance of the BDD100KConverter class
    converter = BDD100KConverter()
    
    # Execute the main conversion process with provided arguments
    converter.convert_dataset(
        labels_dir=args.labels,      # Path to BDD100K labels
        images_dir=args.images,      # Path to BDD100K images
        output_dir=args.output,      # Output directory for YOLO dataset
        train_limit=args.train_limit,    # Limit on training images
        val_limit=args.val_limit,        # Limit on validation images
        test_limit=args.test_limit,      # Limit on test images
        use_default_dims=args.use_default_dims  # Use default dimensions
    )

# Entry point: run main() when script is executed directly
if __name__ == "__main__":
    main()
