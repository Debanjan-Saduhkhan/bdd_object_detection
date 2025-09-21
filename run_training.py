#!/usr/bin/env python3
"""
Complete Training Pipeline for YOLOv5s on BDD100K Dataset

This script runs the complete training pipeline:
1. Prepares the dataset (10 images)
2. Runs YOLOv5s training
3. Provides training results

Usage:
    python run_training.py [--epochs 5] [--batch-size 16]
"""

import subprocess
import sys
import argparse
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(command)}")
    print()
    
    try:
        result = subprocess.run(command, check=True, capture_output=False)
        print(f"\n✓ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ {description} failed with error code: {e.returncode}")
        return False
    except Exception as e:
        print(f"\n✗ Unexpected error during {description}: {e}")
        return False

def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description="Complete YOLOv5s training pipeline")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--img-size", type=int, default=640, help="Input image size")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use (cpu or gpu id)")
    parser.add_argument("--skip-data-prep", action="store_true", help="Skip dataset preparation")
    
    args = parser.parse_args()
    
    print("="*60)
    print("YOLOv5s BDD100K COMPLETE TRAINING PIPELINE")
    print("="*60)
    print(f"Training Configuration:")
    print(f"  - Epochs: {args.epochs}")
    print(f"  - Batch size: {args.batch_size}")
    print(f"  - Image size: {args.img_size}")
    print(f"  - Device: {args.device}")
    print(f"  - Skip data prep: {args.skip_data_prep}")
    print("="*60)
    
    # Step 1: Prepare dataset (unless skipped)
    if not args.skip_data_prep:
        success = run_command(
            [sys.executable, "prepare_training_data.py"],
            "Dataset Preparation (10 images)"
        )
        if not success:
            print("\nDataset preparation failed. Exiting.")
            return 1
    else:
        print("\nSkipping dataset preparation...")
    
    # Step 2: Run training
    training_args = [
        sys.executable, "train_custom.py",
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--img-size", str(args.img_size),
        "--device", args.device
    ]
    
    success = run_command(
        training_args,
        "YOLOv5s Training"
    )
    
    if not success:
        print("\nTraining failed. Exiting.")
        return 1
    
    # Step 3: Summary
    print("\n" + "="*60)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Generated files:")
    print("  - Trained model weights: pretrained_yolov5s/runs/train/yolov5s_bdd100k_10images/weights/")
    print("  - Training plots: pretrained_yolov5s/runs/train/yolov5s_bdd100k_10images/")
    print("  - Dataset: yolo_dataset/")
    print("\nNext steps:")
    print("  1. Check training results and plots")
    print("  2. Use the trained model for inference")
    print("  3. Evaluate model performance")
    print("="*60)
    
    return 0

if __name__ == "__main__":
    exit(main())


