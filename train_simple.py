#!/usr/bin/env python3
"""
Simple Training Script for YOLOv5s on BDD100K Dataset

This script runs a simplified training process that avoids PyTorch compatibility issues.
It uses the existing pretrained weights and fine-tunes on the BDD100K dataset.

Usage:
    python train_simple.py
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def setup_training_environment():
    """Set up the training environment and paths."""
    print("Setting up training environment...")
    
    # Get the current directory
    current_dir = Path.cwd()
    pretrained_dir = current_dir / "pretrained_yolov5s"
    
    if not pretrained_dir.exists():
        print(f"Error: pretrained_yolov5s directory not found at {pretrained_dir}")
        sys.exit(1)
    
    # Change to the pretrained_yolov5s directory
    os.chdir(pretrained_dir)
    print(f"Changed to directory: {pretrained_dir}")
    
    return pretrained_dir

def create_simple_data_config():
    """Use the existing dataset configuration for training."""
    print("Using existing dataset configuration...")
    
    # Use the existing dataset.yaml file
    config_path = Path.cwd().parent / "yolo_dataset" / "dataset.yaml"
    
    if not config_path.exists():
        print(f"Error: Dataset config not found at {config_path}")
        sys.exit(1)
    
    print(f"Using existing data config: {config_path}")
    return config_path

def run_simple_training(data_config, epochs=3, batch_size=4, img_size=640):
    """
    Run simple YOLOv5s training using pretrained weights.
    
    Args:
        data_config: Path to the data configuration file
        epochs: Number of training epochs (default: 3)
        batch_size: Batch size for training (default: 4, small for 10 images)
        img_size: Input image size (default: 640)
    """
    print("Starting simple YOLOv5s training...")
    print(f"Configuration:")
    print(f"  - Data config: {data_config}")
    print(f"  - Epochs: {epochs}")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Image size: {img_size}")
    print(f"  - Using pretrained weights: yolov5s.pt")
    
    # Simple training command using pretrained weights
    cmd = [
        "python", "train.py",
        "--data", str(data_config),
        "--cfg", "yolov5s.yaml",
        "--weights", "weights/yolov5s.pt",  # Use pretrained weights
        "--batch-size", str(batch_size),
        "--epochs", str(epochs),
        "--img-size", str(img_size),
        "--name", "yolov5s_bdd100k_simple",
        "--device", "cpu",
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
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\nTraining failed with error code: {e.returncode}")
        print("Check the output above for error details.")
        return False
    except Exception as e:
        print(f"\nUnexpected error during training: {e}")
        return False

def post_training_analysis():
    """Analyze the training results."""
    print("\nAnalyzing training results...")
    
    # Check for generated files
    runs_dir = Path("runs/train")
    if runs_dir.exists():
        # Find the latest training run
        training_runs = list(runs_dir.glob("yolov5s_bdd100k_simple*"))
        if training_runs:
            latest_run = max(training_runs, key=lambda x: x.stat().st_mtime)
            print(f"Latest training run: {latest_run}")
            
            # Check for generated files
            weights_dir = latest_run / "weights"
            if weights_dir.exists():
                best_weights = weights_dir / "best.pt"
                last_weights = weights_dir / "last.pt"
                
                if best_weights.exists():
                    print(f"✓ Best weights saved: {best_weights}")
                if last_weights.exists():
                    print(f"✓ Last weights saved: {last_weights}")
            
            # Check for results
            results_file = latest_run / "results.txt"
            if results_file.exists():
                print(f"✓ Training results: {results_file}")
            
            # Check for plots
            plots = list(latest_run.glob("*.png"))
            if plots:
                print(f"✓ Generated plots: {len(plots)} files")
                for plot in plots:
                    print(f"  - {plot.name}")
        else:
            print("No training runs found.")
    else:
        print("No runs directory found.")

def main():
    """Main function to orchestrate the training process."""
    parser = argparse.ArgumentParser(description="Simple YOLOv5s training for BDD100K dataset")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for training")
    parser.add_argument("--img-size", type=int, default=640, help="Input image size")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use (cpu or gpu id)")
    
    args = parser.parse_args()
    
    print("="*60)
    print("YOLOv5s BDD100K Simple Training Script")
    print("="*60)
    print(f"Training on 10 images with the following parameters:")
    print(f"  - Epochs: {args.epochs}")
    print(f"  - Batch size: {args.batch_size}")
    print(f"  - Image size: {args.img_size}")
    print(f"  - Device: {args.device}")
    print("="*60)
    
    try:
        # Step 1: Setup environment
        pretrained_dir = setup_training_environment()
        
        # Step 2: Create simple data configuration
        data_config = create_simple_data_config()
        
        # Step 3: Run training
        success = run_simple_training(
            data_config=data_config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            img_size=args.img_size
        )
        
        if success:
            # Step 4: Analyze results
            post_training_analysis()
            
            print("\n" + "="*60)
            print("TRAINING COMPLETED SUCCESSFULLY!")
            print("="*60)
            print("Next steps:")
            print("1. Check the generated weights in runs/train/yolov5s_bdd100k_simple/weights/")
            print("2. Review training plots and results")
            print("3. Use the trained model for inference")
            print("="*60)
        else:
            print("\n" + "="*60)
            print("TRAINING FAILED!")
            print("="*60)
            print("Please check the error messages above and try again.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        sys.exit(1)
    finally:
        # Return to original directory
        os.chdir(Path.cwd().parent)

if __name__ == "__main__":
    main()
