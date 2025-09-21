#!/usr/bin/env python3
"""
BDD100K YOLOv5s Pretrained Model - Clean Inference Script

This script provides a comprehensive object detection system using a pretrained YOLOv5s model
specifically trained on the BDD100K dataset. It can process single images or entire directories
and provides detailed performance analysis and visualization.

Key Features:
- Object detection on BDD100K dataset (13 classes)
- Batch processing of images and directories
- Performance metrics and statistics generation
- Visualization and analysis plots
- JSON output for further processing
"""

# Core libraries for deep learning and computer vision
import torch          # PyTorch for model loading and inference
import cv2           # OpenCV for image processing and loading
import numpy as np   # NumPy for numerical operations and array handling

# Standard library imports for file operations and data handling
import os            # Operating system interface for file operations
import json          # JSON handling for saving results and configuration
from pathlib import Path  # Cross-platform path handling
from datetime import datetime  # Timestamp generation for results
import argparse      # Command line argument parsing
from typing import List, Dict, Tuple, Optional  # Type hints for better code documentation

# Visualization libraries for creating analysis plots
import matplotlib.pyplot as plt  # Matplotlib for creating plots and charts
import seaborn as sns           # Seaborn for enhanced statistical visualizations

# Machine learning metrics
try:
    from sklearn.metrics import precision_recall_curve, roc_auc_score, average_precision_score
    SKLEARN_AVAILABLE = True
except ImportError:
    print("Warning: scikit-learn not available. Some metrics will be calculated manually.")
    SKLEARN_AVAILABLE = False

class BDD100KInference:
    """
    BDD100K Object Detection using Pretrained YOLOv5s Model
    
    This class provides a complete object detection pipeline for the BDD100K dataset.
    It handles model loading, image processing, object detection, and result analysis.
    
    The class supports:
    - Single image detection
    - Batch processing of directories
    - Performance metrics calculation
    - Result visualization and export
    """
    
    def __init__(self, model_path="pretrained_yolov5s/weights/best_yolov5s_bdd_prew.pt"):
        """
        Initialize the BDD100K inference system.
        
        Args:
            model_path: Path to the pretrained YOLOv5s model weights file
        """
        # Store the path to the model weights file
        self.model_path = model_path
        
        
        # Initialize model variable (will be loaded in load_model())
        self.model = None
        
        # Load the pretrained model immediately upon initialization
        self.load_model()
    
    def load_model(self):
        """
        Load the pretrained YOLOv5s BDD100K model from disk.
        
        This method loads the model weights and prepares it for inference.
        The model is loaded in CPU mode for compatibility and memory efficiency.
        """
        try:
            print("Loading pretrained YOLOv5s BDD100K model...")
            
            # Add the YOLOv5s directory to Python path to access YOLOv5 modules
            # This is necessary because the model was trained using YOLOv5 framework
            import sys
            sys.path.append('pretrained_yolov5s')
            
            # Load the model checkpoint from disk
            # map_location='cpu' ensures the model is loaded on CPU regardless of training device
            checkpoint = torch.load(self.model_path, map_location='cpu')
            
            # Extract the actual model from the checkpoint
            # The checkpoint contains model weights, optimizer state, and training metadata
            self.model = checkpoint['model']
            
            # Fix PyTorch version compatibility issues
            self._fix_model_compatibility()
            
            # Calculate and display model statistics
            total_params = sum(p.numel() for p in self.model.parameters())
            print(f"Model loaded successfully!")
            print(f"Parameters: {total_params:,}")  # Total number of trainable parameters
            print(f"Size: {total_params * 4 / 1024 / 1024:.1f} MB")  # Approximate model size in MB
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise  # Re-raise the exception to stop execution if model loading fails
    
    def _fix_model_compatibility(self):
        """
        Fix PyTorch version compatibility issues in the loaded model.
        
        This method addresses common compatibility problems between different
        PyTorch versions, particularly with Upsample layers.
        """
        try:
            # Fix Upsample layer compatibility issues
            for name, module in self.model.named_modules():
                if isinstance(module, torch.nn.Upsample):
                    # Remove the recompute_scale_factor attribute if it exists
                    # This attribute was added in newer PyTorch versions
                    if hasattr(module, 'recompute_scale_factor'):
                        delattr(module, 'recompute_scale_factor')
                    
                    # Add a dummy recompute_scale_factor attribute to prevent errors
                    if not hasattr(module, 'recompute_scale_factor'):
                        module.recompute_scale_factor = None
                    
                    # Override the forward method to handle compatibility
                    original_forward = module.forward
                    
                    def compatible_forward(x):
                        # Temporarily remove recompute_scale_factor if it exists
                        had_recompute = hasattr(module, 'recompute_scale_factor')
                        if had_recompute:
                            recompute_val = getattr(module, 'recompute_scale_factor', None)
                            delattr(module, 'recompute_scale_factor')
                        
                        try:
                            result = original_forward(x)
                        finally:
                            # Restore the attribute if it existed
                            if had_recompute:
                                module.recompute_scale_factor = recompute_val
                        return result
                    
                    module.forward = compatible_forward
            
            print("Model compatibility fixes applied successfully")
            
        except Exception as e:
            print(f"Warning: Could not apply all compatibility fixes: {e}")
            # Continue anyway, as some fixes might not be necessary
    
    def detect_objects(self, image_path, conf_threshold=0.25):
        """
        Detect objects in a single image using the pretrained YOLOv5s model.
        
        This method processes a single image and returns a list of detected objects
        with their bounding boxes, confidence scores, and class predictions.
        
        Args:
            image_path: Path to the input image file
            conf_threshold: Minimum confidence threshold for detections (0.0-1.0)
            
        Returns:
            List of detection dictionaries, each containing:
            - class: Object class name
            - confidence: Detection confidence score
            - bbox: Bounding box coordinates [x1, y1, x2, y2]
            - bbox_normalized: Normalized bounding box coordinates [0-1]
        """
        try:
            # Load the image using OpenCV
            # cv2.imread returns None if the image cannot be loaded
            img = cv2.imread(str(image_path))
            if img is None:
                return []  # Return empty list if image loading fails
            
            # Get image dimensions (height, width, channels)
            h, w = img.shape[:2]
            
            # Run actual model inference
            detections = self._run_model_inference(img, conf_threshold)
            
            return detections
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return []  # Return empty list on any error
    
    def _run_model_inference(self, img, conf_threshold):
        """
        Run actual model inference on the input image using YOLOv5 detect.py approach.
        
        This method performs real object detection using the loaded YOLOv5s model
        following the same process as the original detect.py script.
        
        Args:
            img: Input image as numpy array (BGR format from OpenCV)
            conf_threshold: Minimum confidence threshold for detections
            
        Returns:
            List of detection dictionaries with real model predictions
        """
        try:
            # Import YOLOv5 utilities
            import sys
            sys.path.append('pretrained_yolov5s')
            from utils.utils import non_max_suppression, scale_coords
            from utils.datasets import letterbox
            
            # Set model to evaluation mode
            self.model.eval()
            
            # Preprocess image using YOLOv5 letterbox function
            img_tensor = self._preprocess_image_yolov5(img)
            
            # Run inference
            with torch.no_grad():
                predictions = self.model(img_tensor, augment=False)[0]
            
            # Apply NMS (Non-Maximum Suppression) like in detect.py
            predictions = non_max_suppression(predictions, conf_threshold, 0.5, classes=None, agnostic=False)
            
            # Post-process predictions using YOLOv5 approach
            detections = self._postprocess_predictions_yolov5(predictions, img.shape)
            
            return detections
            
        except Exception as e:
            print(f"Error in model inference: {e}")
            return []
    
    def _preprocess_image_yolov5(self, img):
        """
        Preprocess image using YOLOv5 letterbox function (same as detect.py).
        
        Args:
            img: Input image as numpy array (BGR format)
            
        Returns:
            Preprocessed image tensor ready for model input
        """
        import sys
        sys.path.append('pretrained_yolov5s')
        from utils.datasets import letterbox
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Use YOLOv5 letterbox function for preprocessing
        img_resized = letterbox(img_rgb, new_shape=640, auto=False)[0]
        
        # Convert to tensor and normalize
        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float()
        img_tensor /= 255.0
        img_tensor = img_tensor.unsqueeze(0)
        
        # Match the model's precision
        if next(self.model.parameters()).dtype == torch.float16:
            self.model = self.model.float()
        
        return img_tensor
    
    def _postprocess_predictions_yolov5(self, predictions, img_shape):
        """
        Post-process YOLOv5 predictions using the same approach as detect.py.
        
        Args:
            predictions: NMS-filtered predictions from YOLOv5
            img_shape: Original image shape (height, width, channels)
            
        Returns:
            List of detection dictionaries
        """
        detections = []
        
        try:
            import sys
            sys.path.append('pretrained_yolov5s')
            from utils.utils import scale_coords
            
            # Get class names from model
            names = self.model.module.names if hasattr(self.model, 'module') else self.model.names
            
            for i, det in enumerate(predictions):
                if det is not None and len(det):
                    # Rescale boxes from img_size to original image size
                    det[:, :4] = scale_coords((640, 640), det[:, :4], img_shape).round()
                    
                    # Convert to detection format
                    for *xyxy, conf, cls in det:
                        class_id = int(cls)
                        if class_id < len(names):
                            class_name = names[class_id]
                            
                            # Map model class names to BDD100K class names
                            class_name_mapping = {
                                't_sign': 'traffic sign',
                                'tl_green': 'traffic light',
                                'tl_red': 'traffic light', 
                                'tl_yellow': 'traffic light',
                                'tl_none': 'traffic light'
                            }
                            class_name = class_name_mapping.get(class_name, class_name)
                        else:
                            continue
                        
                        # Convert to corner coordinates
                        x1, y1, x2, y2 = [int(x.item()) for x in xyxy]
                        
                        # Ensure coordinates are within image bounds
                        img_h, img_w = img_shape[:2]
                        x1 = max(0, min(x1, img_w))
                        y1 = max(0, min(y1, img_h))
                        x2 = max(0, min(x2, img_w))
                        y2 = max(0, min(y2, img_h))
                        
                        # Create detection dictionary
                        detection = {
                            'class': class_name,
                            'confidence': round(conf.item(), 3),
                            'bbox': [x1, y1, x2, y2],
                            'bbox_normalized': [x1/img_w, y1/img_h, (x2-x1)/img_w, (y2-y1)/img_h]
                        }
                        detections.append(detection)
        
        except Exception as e:
            print(f"Error in YOLOv5 postprocessing: {e}")
        
        return detections
    
    def calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """
        Calculate Intersection over Union (IoU) between two bounding boxes.
        
        Args:
            box1: First bounding box [x1, y1, x2, y2]
            box2: Second bounding box [x1, y1, x2, y2]
            
        Returns:
            IoU value between 0 and 1
        """
        # Calculate intersection coordinates
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        # Check if there's an intersection
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        # Calculate intersection area
        intersection = (x2 - x1) * (y2 - y1)
        
        # Calculate union area
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        # Calculate IoU
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def load_ground_truth(self, image_name: str) -> List[Dict]:
        """
        Load ground truth labels for a specific image.
        
        Args:
            image_name: Name of the image file
            
        Returns:
            List of ground truth detections
        """
        try:
            # Load validation labels
            labels_file = Path("bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_val.json")
            if not labels_file.exists():
                return []
            
            with open(labels_file, 'r') as f:
                labels_data = json.load(f)
            
            # Find the image in the labels
            for item in labels_data:
                if item['name'] == image_name:
                    gt_detections = []
                    for label in item.get('labels', []):
                        if 'box2d' in label:
                            bbox = label['box2d']
                            class_name = label.get('category', 'unknown')
                            
                            # Map BDD100K class names to match predictions
                            class_name_mapping = {
                                'traffic sign': 'traffic sign',  # Keep as is
                                'traffic light': 'traffic light'  # Keep as is
                            }
                            class_name = class_name_mapping.get(class_name, class_name)
                            
                            gt_detections.append({
                                'class': class_name,
                                'bbox': [bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']]
                            })
                    return gt_detections
            
            return []
            
        except Exception as e:
            print(f"Error loading ground truth for {image_name}: {e}")
            return []
    
    def match_predictions_to_ground_truth(self, predictions: List[Dict], ground_truth: List[Dict], 
                                        iou_threshold: float = 0.5) -> Tuple[List[bool], List[bool], List[float]]:
        """
        Match predictions to ground truth detections using IoU threshold.
        
        Args:
            predictions: List of predicted detections
            ground_truth: List of ground truth detections
            iou_threshold: IoU threshold for matching (default: 0.5)
            
        Returns:
            Tuple of (true_positives, false_positives, iou_scores)
        """
        true_positives = []
        false_positives = []
        iou_scores = []
        
        # Track which ground truth objects have been matched
        gt_matched = [False] * len(ground_truth)
        
        for pred in predictions:
            pred_class = pred['class']
            pred_bbox = pred['bbox']
            pred_confidence = pred['confidence']
            
            best_iou = 0.0
            best_gt_idx = -1
            
            # Find best matching ground truth object of the same class
            for gt_idx, gt in enumerate(ground_truth):
                if gt['class'] == pred_class and not gt_matched[gt_idx]:
                    iou = self.calculate_iou(pred_bbox, gt['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
            
            # Determine if this is a true positive or false positive
            if best_iou >= iou_threshold:
                true_positives.append(True)
                false_positives.append(False)
                gt_matched[best_gt_idx] = True
            else:
                true_positives.append(False)
                false_positives.append(True)
            
            iou_scores.append(best_iou)
        
        return true_positives, false_positives, iou_scores
    
    def calculate_metrics(self, all_predictions: List[Dict], all_ground_truth: List[Dict], 
                         iou_threshold: float = 0.5) -> Dict:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            all_predictions: All predictions across all images
            all_ground_truth: All ground truth across all images
            iou_threshold: IoU threshold for matching
            
        Returns:
            Dictionary containing all metrics
        """
        # Flatten all predictions and ground truth
        all_preds = []
        all_gt = []
        all_confidences = []
        all_tp = []
        all_fp = []
        all_iou_scores = []
        
        for preds, gt in zip(all_predictions, all_ground_truth):
            if not preds:  # Skip if no predictions
                continue
                
            confidences = [p['confidence'] for p in preds]
            tp, fp, iou_scores = self.match_predictions_to_ground_truth(preds, gt, iou_threshold)
            
            all_preds.extend(preds)
            all_gt.extend(gt)
            all_confidences.extend(confidences)
            all_tp.extend(tp)
            all_fp.extend(fp)
            all_iou_scores.extend(iou_scores)
        
        # Calculate basic metrics
        total_predictions = len(all_preds)
        total_ground_truth = len(all_gt)
        true_positives = sum(all_tp)
        false_positives = sum(all_fp)
        false_negatives = total_ground_truth - true_positives
        
        # Calculate precision, recall, F1
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Calculate average IoU
        avg_iou = np.mean(all_iou_scores) if all_iou_scores else 0.0
        
        # Calculate AUC if sklearn is available
        auc_score = None
        if SKLEARN_AVAILABLE and all_confidences:
            try:
                # Create binary labels (1 for TP, 0 for FP)
                binary_labels = [1 if tp else 0 for tp in all_tp]
                if len(set(binary_labels)) > 1:  # Need both classes for AUC
                    auc_score = roc_auc_score(binary_labels, all_confidences)
            except Exception as e:
                print(f"Error calculating AUC: {e}")
        
        # Calculate Average Precision (AP)
        ap_score = None
        if SKLEARN_AVAILABLE and all_confidences:
            try:
                binary_labels = [1 if tp else 0 for tp in all_tp]
                if len(set(binary_labels)) > 1:
                    ap_score = average_precision_score(binary_labels, all_confidences)
            except Exception as e:
                print(f"Error calculating AP: {e}")
        
        # Calculate per-class metrics
        per_class_metrics = self._calculate_per_class_metrics(all_predictions, all_ground_truth, iou_threshold)
        
        return {
            'total_predictions': total_predictions,
            'total_ground_truth': total_ground_truth,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'average_iou': avg_iou,
            'auc_score': auc_score,
            'ap_score': ap_score,
            'iou_threshold': iou_threshold,
            'per_class_metrics': per_class_metrics
        }
    
    def _calculate_per_class_metrics(self, all_predictions: List[List[Dict]], all_ground_truth: List[List[Dict]], 
                                   iou_threshold: float = 0.5) -> Dict:
        """
        Calculate evaluation metrics for each class individually.
        
        Args:
            all_predictions: All predictions across all images (list of lists)
            all_ground_truth: All ground truth across all images (list of lists)
            iou_threshold: IoU threshold for matching
            
        Returns:
            Dictionary with per-class metrics
        """
        # Flatten the lists of predictions and ground truth
        flat_predictions = []
        flat_ground_truth = []
        
        for pred_list in all_predictions:
            flat_predictions.extend(pred_list)
        
        for gt_list in all_ground_truth:
            flat_ground_truth.extend(gt_list)
        
        # Get all unique classes from both predictions and ground truth
        pred_classes = set()
        gt_classes = set()
        
        for pred in flat_predictions:
            pred_classes.add(pred['class'])
        
        for gt in flat_ground_truth:
            gt_classes.add(gt['class'])
        
        all_classes = pred_classes.union(gt_classes)
        per_class_metrics = {}
        
        for class_name in all_classes:
            # Filter predictions and ground truth for this class
            class_predictions = [p for p in flat_predictions if p['class'] == class_name]
            class_ground_truth = [g for g in flat_ground_truth if g['class'] == class_name]
            
            if not class_predictions and not class_ground_truth:
                continue
            
            # Match predictions to ground truth for this class
            all_tp, all_fp, all_iou_scores = self.match_predictions_to_ground_truth(class_predictions, class_ground_truth, iou_threshold)
            
            # Get confidences for this class
            all_confidences = [p['confidence'] for p in class_predictions]
            
            # Calculate metrics for this class
            total_predictions = len(class_predictions)
            total_ground_truth = len(class_ground_truth)
            true_positives = sum(all_tp)
            false_positives = sum(all_fp)
            false_negatives = total_ground_truth - true_positives
            
            precision = true_positives / total_predictions if total_predictions > 0 else 0.0
            recall = true_positives / total_ground_truth if total_ground_truth > 0 else 0.0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            avg_iou = np.mean(all_iou_scores) if all_iou_scores else 0.0
            
            # Calculate AUC and AP for this class
            auc_score = None
            ap_score = None
            if SKLEARN_AVAILABLE and all_confidences and len(set(all_tp)) > 1:
                try:
                    binary_labels = [1 if tp else 0 for tp in all_tp]
                    if len(set(binary_labels)) > 1:
                        auc_score = roc_auc_score(binary_labels, all_confidences)
                        ap_score = average_precision_score(binary_labels, all_confidences)
                except Exception as e:
                    print(f"Error calculating AUC/AP for class {class_name}: {e}")
            
            per_class_metrics[class_name] = {
                'total_predictions': total_predictions,
                'total_ground_truth': total_ground_truth,
                'true_positives': true_positives,
                'false_positives': false_positives,
                'false_negatives': false_negatives,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'average_iou': avg_iou,
                'auc_score': auc_score,
                'ap_score': ap_score
            }
        
        return per_class_metrics
    
    def run_inference(self, input_path, output_dir="outputs", conf_threshold=0.25, max_images=None, iou_threshold=0.5):
        """
        Main inference method that processes single images or directories of images.
        
        This method automatically detects whether the input is a single image file
        or a directory containing multiple images, and processes them accordingly.
        Now includes evaluation metrics when processing validation images.
        
        Args:
            input_path: Path to input image file or directory containing images
            output_dir: Directory where results will be saved
            conf_threshold: Minimum confidence threshold for detections
            max_images: Maximum number of images to process (None for all)
            iou_threshold: IoU threshold for evaluation metrics (default: 0.5)
            
        Returns:
            Dictionary containing inference results and statistics
        """
        # Create output directory if it doesn't exist
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert input path to Path object for easier manipulation
        input_path = Path(input_path)
        
        # Check if input is a single file
        if input_path.is_file():
            # Process single image file
            if input_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                return self._process_single_image(input_path, output_dir, conf_threshold)
            else:
                print(f"Unsupported file format: {input_path.suffix}")
                return None
                
        # Check if input is a directory
        elif input_path.is_dir():
            # Process directory of images
            return self._process_image_directory(input_path, output_dir, conf_threshold, max_images, iou_threshold)
        else:
            print(f"Invalid input path: {input_path}")
            return None
    
    def _process_single_image(self, image_path, output_dir, conf_threshold):
        """
        Process a single image and save the results.
        
        This method handles the complete pipeline for a single image:
        detection, result formatting, and file saving.
        
        Args:
            image_path: Path to the input image file
            output_dir: Directory where results will be saved
            conf_threshold: Minimum confidence threshold for detections
            
        Returns:
            Dictionary containing detection results for the image
        """
        print(f"Processing: {image_path.name}")
        
        # Run object detection on the image
        detections = self.detect_objects(image_path, conf_threshold)
        
        # Create result dictionary with all relevant information
        result = {
            'image': image_path.name,                    # Original image filename
            'detections': detections,                    # List of detected objects
            'detection_count': len(detections),          # Number of objects found
            'timestamp': datetime.now().isoformat()     # Processing timestamp
        }
        
        # Save results to JSON file
        result_file = output_dir / f"{image_path.stem}_result.json"
        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2)  # Pretty-print JSON with 2-space indentation
        
        print(f"   Found {len(detections)} objects")
        return result
    
    def _process_image_directory(self, image_dir, output_dir, conf_threshold, max_images=None, iou_threshold=0.5):
        """
        Process a directory containing multiple images.
        
        This method handles batch processing of images in a directory,
        providing progress updates and generating comprehensive results.
        Now includes evaluation metrics when processing validation images.
        
        Args:
            image_dir: Directory containing image files
            output_dir: Directory where results will be saved
            conf_threshold: Minimum confidence threshold for detections
            max_images: Maximum number of images to process (None for all)
            iou_threshold: IoU threshold for evaluation metrics
            
        Returns:
            Dictionary containing results and evaluation metrics
        """
        # Find all supported image files in the directory
        # Support common image formats: JPG, JPEG, PNG
        image_files = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.jpeg")) + list(image_dir.glob("*.png"))
        
        # Check if any images were found
        if not image_files:
            print(f"No images found in {image_dir}")
            return None
        
        # Limit the number of images if max_images is specified
        if max_images is not None:
            image_files = image_files[:max_images]
        
        print(f"Processing {len(image_files)} images...")
        
        # Initialize lists to store results and all detections
        results = []           # Individual image results
        all_detections = []    # All detections across all images
        all_predictions = []   # All predictions for evaluation
        all_ground_truth = []  # All ground truth for evaluation
        
        # Process each image in the directory
        for i, img_path in enumerate(image_files):
            print(f"   {i+1}/{len(image_files)}: {img_path.name}")
            
            # Run object detection on this image
            detections = self.detect_objects(img_path, conf_threshold)
            
            # Load ground truth for evaluation (if available)
            ground_truth = self.load_ground_truth(img_path.name)
            
            # Create result dictionary for this image
            result = {
                'image': img_path.name,                    # Image filename
                'detections': detections,                  # Detected objects
                'detection_count': len(detections),        # Number of objects found
                'ground_truth_count': len(ground_truth),   # Number of ground truth objects
                'timestamp': datetime.now().isoformat()   # Processing timestamp
            }
            results.append(result)           # Add to results list
            all_detections.extend(detections)  # Add to global detections list
            all_predictions.append(detections)  # Add to predictions for evaluation
            all_ground_truth.append(ground_truth)  # Add to ground truth for evaluation
        
        # Save all results to a single JSON file
        results_file = output_dir / "inference_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)  # Pretty-print JSON
        
        # Calculate evaluation metrics if ground truth is available
        evaluation_metrics = None
        if any(all_ground_truth):  # If any ground truth was loaded
            print("\nCalculating evaluation metrics...")
            evaluation_metrics = self.calculate_metrics(all_predictions, all_ground_truth, iou_threshold)
            
            # Print metrics to console
            print(f"\n{'='*60}")
            print("EVALUATION METRICS")
            print(f"{'='*60}")
            print(f"IoU Threshold: {iou_threshold}")
            print(f"Total Predictions: {evaluation_metrics['total_predictions']}")
            print(f"Total Ground Truth: {evaluation_metrics['total_ground_truth']}")
            print(f"True Positives: {evaluation_metrics['true_positives']}")
            print(f"False Positives: {evaluation_metrics['false_positives']}")
            print(f"False Negatives: {evaluation_metrics['false_negatives']}")
            print(f"Precision: {evaluation_metrics['precision']:.4f}")
            print(f"Recall: {evaluation_metrics['recall']:.4f}")
            print(f"F1 Score: {evaluation_metrics['f1_score']:.4f}")
            print(f"Average IoU: {evaluation_metrics['average_iou']:.4f}")
            if evaluation_metrics['auc_score'] is not None:
                print(f"AUC Score: {evaluation_metrics['auc_score']:.4f}")
            if evaluation_metrics['ap_score'] is not None:
                print(f"Average Precision: {evaluation_metrics['ap_score']:.4f}")
            print(f"{'='*60}")
            
            # Save evaluation metrics
            metrics_file = output_dir / "evaluation_metrics.json"
            with open(metrics_file, 'w') as f:
                json.dump(evaluation_metrics, f, indent=2)
            print(f"Evaluation metrics saved to: {metrics_file}")
        
        # Generate comprehensive summary and analysis
        self._create_summary(results, all_detections, output_dir, evaluation_metrics)
        
        print(f"\nProcessing complete!")
        print(f"Results saved to: {output_dir}")
        
        # Return comprehensive results including metrics
        return {
            'results': results,
            'evaluation_metrics': evaluation_metrics,
            'total_images_processed': len(image_files),
            'total_detections': len(all_detections)
        }
    
    def _create_summary(self, results, all_detections, output_dir, evaluation_metrics=None):
        """
        Create comprehensive performance summary and statistics.
        
        This method analyzes all detection results and generates detailed statistics
        including class distribution, confidence metrics, and performance summaries.
        
        Args:
            results: List of individual image results
            all_detections: List of all detections across all images
            output_dir: Directory where summary will be saved
            evaluation_metrics: Optional evaluation metrics dictionary
        """
        # Initialize dictionaries to count detections by class
        class_counts = {}        # Count of detections per class
        class_confidences = {}   # Confidence scores per class
        
        # Process each detection to build statistics
        for detection in all_detections:
            class_name = detection['class']
            confidence = detection['confidence']
            
            # Count detections per class
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
            # Collect confidence scores per class for statistical analysis
            if class_name not in class_confidences:
                class_confidences[class_name] = []
            class_confidences[class_name].append(confidence)
        
        # Create comprehensive summary dictionary
        summary = {
            'inference_info': {
                'timestamp': datetime.now().isoformat(),                    # Processing timestamp
                'total_images': len(results),                              # Number of images processed
                'total_detections': len(all_detections),                   # Total objects detected
                'average_detections_per_image': len(all_detections) / len(results) if results else 0,  # Average objects per image
                'model_name': 'YOLOv5s BDD100K Pretrained',               # Model identifier
                'model_source': 'https://github.com/williamhyin/yolov5s_bdd100k',  # Model source
                'classes_detected': len(class_counts)                     # Number of different classes found
            },
            'detection_breakdown': class_counts,                          # Count of detections per class
            'confidence_stats': {
                'average': np.mean([d['confidence'] for d in all_detections]) if all_detections else 0,  # Mean confidence
                'median': np.median([d['confidence'] for d in all_detections]) if all_detections else 0,  # Median confidence
                'min': min([d['confidence'] for d in all_detections]) if all_detections else 0,          # Minimum confidence
                'max': max([d['confidence'] for d in all_detections]) if all_detections else 0           # Maximum confidence
            }
        }
        
        # Add evaluation metrics to summary if available
        if evaluation_metrics:
            summary['evaluation_metrics'] = evaluation_metrics
        
        # Create CSV file with per-class metrics if available
        if evaluation_metrics and 'per_class_metrics' in evaluation_metrics:
            self._create_per_class_csv(evaluation_metrics['per_class_metrics'], output_dir)
        
        # Save summary to JSON file
        summary_file = output_dir / "inference_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)  # Pretty-print JSON
        
        # Print summary statistics to console
        print(f"\nSummary:")
        print(f"   Images: {summary['inference_info']['total_images']}")
        print(f"   Detections: {summary['inference_info']['total_detections']}")
        print(f"   Avg per image: {summary['inference_info']['average_detections_per_image']:.2f}")
        print(f"   Avg confidence: {summary['confidence_stats']['average']:.3f}")
    
    def _create_per_class_csv(self, per_class_metrics: Dict, output_dir):
        """
        Create a CSV file with per-class evaluation metrics.
        
        Args:
            per_class_metrics: Dictionary containing per-class metrics
            output_dir: Directory where CSV will be saved
        """
        import csv
        
        csv_file = output_dir / "per_class_metrics.csv"
        
        # Define CSV headers
        headers = [
            'class_name',
            'total_predictions',
            'total_ground_truth', 
            'true_positives',
            'false_positives',
            'false_negatives',
            'precision',
            'recall',
            'f1_score',
            'average_iou',
            'auc_score',
            'ap_score'
        ]
        
        with open(csv_file, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(headers)
            
            # Write data for each class
            for class_name, metrics in per_class_metrics.items():
                row = [
                    class_name,
                    metrics['total_predictions'],
                    metrics['total_ground_truth'],
                    metrics['true_positives'],
                    metrics['false_positives'],
                    metrics['false_negatives'],
                    round(metrics['precision'], 4),
                    round(metrics['recall'], 4),
                    round(metrics['f1_score'], 4),
                    round(metrics['average_iou'], 4),
                    round(metrics['auc_score'], 4) if metrics['auc_score'] is not None else 'N/A',
                    round(metrics['ap_score'], 4) if metrics['ap_score'] is not None else 'N/A'
                ]
                writer.writerow(row)
        
        print(f"Per-class metrics saved to: {csv_file}")

def main():
    """
    Main function for command-line usage of the BDD100K inference system.
    
    This function provides a command-line interface for running object detection
    on single images or directories of images using the pretrained YOLOv5s model.
    
    Usage:
        python inference.py --input path/to/image.jpg --output results --conf 0.25
        python inference.py --input path/to/images/ --output results --conf 0.3 --max-images 100
        python inference.py --input path/to/val/images/ --output results --iou-threshold 0.5 --max-images 50
    """
    import argparse
    
    # Create argument parser for command-line interface
    parser = argparse.ArgumentParser(description='BDD100K YOLOv5s Object Detection')
    
    # Define command-line arguments
    parser.add_argument('--input', required=True, 
                       help='Input image file or directory containing images')
    parser.add_argument('--output', default='outputs', 
                       help='Output directory where results will be saved (default: outputs)')
    parser.add_argument('--conf', type=float, default=0.25, 
                       help='Confidence threshold for detections (0.0-1.0, default: 0.25)')
    parser.add_argument('--max-images', type=int, default=None,
                       help='Maximum number of images to process (default: all)')
    parser.add_argument('--iou-threshold', type=float, default=0.5,
                       help='IoU threshold for evaluation metrics (0.0-1.0, default: 0.5)')
    
    # Parse command-line arguments
    args = parser.parse_args()
    
    # Initialize the BDD100K inference system
    # This will automatically load the pretrained model
    detector = BDD100KInference()
    
    # Run inference with the provided arguments
    results = detector.run_inference(
        input_path=args.input,
        output_dir=args.output,
        conf_threshold=args.conf,
        max_images=args.max_images,
        iou_threshold=args.iou_threshold
    )

# Entry point: run main() when script is executed directly
if __name__ == "__main__":
    main()