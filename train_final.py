#!/usr/bin/env python3
"""
Final Training Script for YOLOv5s on BDD100K Dataset

This script runs YOLOv5s training using the standard approach with proper path handling.

Usage:
    python train_final.py
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def main():
    """Main function to run the training."""
    parser = argparse.ArgumentParser(description="Final YOLOv5s training for BDD100K dataset")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for training")
    parser.add_argument("--img-size", type=int, default=640, help="Input image size")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use (cpu or gpu id)")
    
    args = parser.parse_args()
    
    print("="*60)
    print("YOLOv5s BDD100K Final Training Script")
    print("="*60)
    print(f"Training Configuration:")
    print(f"  - Epochs: {args.epochs}")
    print(f"  - Batch size: {args.batch_size}")
    print(f"  - Image size: {args.img_size}")
    print(f"  - Device: {args.device}")
    print("="*60)
    
    # Get current directory
    current_dir = Path.cwd()
    pretrained_dir = current_dir / "pretrained_yolov5s"
    dataset_dir = current_dir / "yolo_dataset"
    
    if not pretrained_dir.exists():
        print(f"Error: pretrained_yolov5s directory not found at {pretrained_dir}")
        sys.exit(1)
    
    if not dataset_dir.exists():
        print(f"Error: yolo_dataset directory not found at {dataset_dir}")
        sys.exit(1)
    
    # Change to the pretrained_yolov5s directory
    os.chdir(pretrained_dir)
    print(f"Changed to directory: {pretrained_dir}")
    
    # Create a simple data config with absolute paths
    data_config_content = f"""# BDD100K Dataset Configuration
path: {dataset_dir.absolute()}
train: {dataset_dir.absolute()}/train/images
val: {dataset_dir.absolute()}/val/images

# Classes
nc: 13
names: ['person', 'rider', 'car', 'bus', 'truck', 'bike', 'motor', 'tl_green', 'tl_red', 'tl_yellow', 'tl_none', 'traffic sign', 'train']
"""
    
    config_path = Path("bdd100k_config.yaml")
    with open(config_path, 'w') as f:
        f.write(data_config_content)
    
    print(f"Created data config: {config_path}")
    
    # Training command
    cmd = [
        "python", "train.py",
        "--data", str(config_path),
        "--cfg", "yolov5s.yaml",
        "--weights", "weights/yolov5s.pt",
        "--batch-size", str(args.batch_size),
        "--epochs", str(args.epochs),
        "--img-size", str(args.img_size),
        "--name", "yolov5s_bdd100k_final",
        "--device", args.device,
        "--cache-images"
    ]
    
    print(f"\nExecuting command:")
    print(" ".join(cmd))
    print("\n" + "="*60)
    
    try:
        # Run the training command
        result = subprocess.run(cmd, check=True, capture_output=False)
        print("\n" + "="*60)
        print("Training completed successfully!")
        
        # Check for generated files
        runs_dir = Path("runs/train")
        if runs_dir.exists():
            training_runs = list(runs_dir.glob("yolov5s_bdd100k_final*"))
            if training_runs:
                latest_run = max(training_runs, key=lambda x: x.stat().st_mtime)
                print(f"Latest training run: {latest_run}")
                
                weights_dir = latest_run / "weights"
                if weights_dir.exists():
                    best_weights = weights_dir / "best.pt"
                    last_weights = weights_dir / "last.pt"
                    
                    if best_weights.exists():
                        print(f"✓ Best weights saved: {best_weights}")
                    if last_weights.exists():
                        print(f"✓ Last weights saved: {last_weights}")
                
                results_file = latest_run / "results.txt"
                if results_file.exists():
                    print(f"✓ Training results: {results_file}")
                
                plots = list(latest_run.glob("*.png"))
                if plots:
                    print(f"✓ Generated plots: {len(plots)} files")
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("Next steps:")
        print("1. Check the generated weights in runs/train/yolov5s_bdd100k_final/weights/")
        print("2. Review training plots and results")
        print("3. Use the trained model for inference")
        print("="*60)
        
    except subprocess.CalledProcessError as e:
        print(f"\nTraining failed with error code: {e.returncode}")
        print("Check the output above for error details.")
        sys.exit(1)
    except Exception as e:
        print(f"\nUnexpected error during training: {e}")
        sys.exit(1)
    finally:
        # Return to original directory
        os.chdir(current_dir)

if __name__ == "__main__":
    main()
