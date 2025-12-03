#!/usr/bin/env python
"""
Run inference on images using the trained Age-Gender model.

Usage:
    python run_inference.py --image path/to/image.jpg
    python run_inference.py --image-dir path/to/images/ --output results.json
    python run_inference.py --webcam
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import cv2
import numpy as np

from src.inference.predictor import AgeGenderPredictor
from src.utils.helpers import get_device


def parse_args():
    parser = argparse.ArgumentParser(description='Run Age-Gender Prediction Inference')
    
    # Input arguments
    parser.add_argument('--image', type=str, default=None,
                        help='Path to single image')
    parser.add_argument('--image-dir', type=str, default=None,
                        help='Path to directory of images')
    parser.add_argument('--webcam', action='store_true',
                        help='Use webcam for real-time inference')
    
    # Model arguments
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--onnx', type=str, default=None,
                        help='Path to ONNX model (use instead of PyTorch)')
    
    # Inference arguments
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda, cpu, mps)')
    parser.add_argument('--gradcam', action='store_true',
                        help='Generate Grad-CAM visualizations')
    parser.add_argument('--uncertainty', action='store_true',
                        help='Estimate prediction uncertainty')
    parser.add_argument('--mc-samples', type=int, default=10,
                        help='Number of Monte Carlo samples for uncertainty')
    
    # Output arguments
    parser.add_argument('--output', type=str, default=None,
                        help='Path to save results JSON')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Directory to save visualizations')
    parser.add_argument('--show', action='store_true',
                        help='Display results in window')
    
    return parser.parse_args()


def process_single_image(predictor, image_path, args):
    """Process a single image."""
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return None
    
    # Run prediction
    result = predictor.predict(
        image,
        include_gradcam=args.gradcam,
        estimate_uncertainty=args.uncertainty,
        mc_samples=args.mc_samples
    )
    
    if result is None:
        print(f"No face detected in {image_path}")
        return None
    
    # Print results
    print(f"\nResults for {image_path}:")
    print(f"  Age: {result['age']:.1f}", end="")
    if 'age_uncertainty' in result:
        print(f" ± {result['age_uncertainty']:.1f}", end="")
    print()
    print(f"  Gender: {result['gender']} ({result['gender_confidence']*100:.1f}%)")
    
    # Visualize if requested
    if args.show or args.output_dir:
        vis_image = predictor.visualize(image, result)
        
        if args.show:
            cv2.imshow('Age-Gender Prediction', vis_image)
            cv2.waitKey(0)
        
        if args.output_dir:
            output_path = Path(args.output_dir) / f"{Path(image_path).stem}_result.jpg"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), vis_image)
            print(f"  Saved visualization to {output_path}")
    
    return {
        'image': str(image_path),
        'age': float(result['age']),
        'age_uncertainty': float(result.get('age_uncertainty', 0)),
        'gender': result['gender'],
        'gender_confidence': float(result['gender_confidence'])
    }


def process_directory(predictor, image_dir, args):
    """Process all images in a directory."""
    image_dir = Path(image_dir)
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    
    image_paths = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in extensions
    ]
    
    if not image_paths:
        print(f"No images found in {image_dir}")
        return []
    
    print(f"Processing {len(image_paths)} images...")
    
    results = []
    for i, image_path in enumerate(image_paths):
        print(f"\n[{i+1}/{len(image_paths)}] Processing {image_path.name}")
        result = process_single_image(predictor, image_path, args)
        if result:
            results.append(result)
    
    return results


def run_webcam(predictor, args):
    """Run real-time inference on webcam."""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Starting webcam inference... Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run prediction
        result = predictor.predict(
            frame,
            include_gradcam=args.gradcam,
            estimate_uncertainty=False  # Disable for speed
        )
        
        # Visualize
        if result:
            vis_frame = predictor.visualize(frame, result)
        else:
            vis_frame = frame.copy()
            cv2.putText(vis_frame, "No face detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('Age-Gender Prediction', vis_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


def main():
    args = parse_args()
    
    # Validate arguments
    if not any([args.image, args.image_dir, args.webcam]):
        print("Error: Must specify --image, --image-dir, or --webcam")
        sys.exit(1)
    
    # Get device
    if args.device:
        device = args.device
    else:
        device = get_device()
    
    print("\n" + "="*60)
    print("Age-Gender Prediction Inference")
    print("="*60)
    
    # Load predictor
    print("\nLoading model...")
    if args.onnx:
        from exports.onnx_inference import ONNXPredictor
        predictor = ONNXPredictor(args.onnx)
        print(f"Loaded ONNX model from {args.onnx}")
    else:
        predictor = AgeGenderPredictor(
            model_path=args.checkpoint,
            device=device
        )
        print(f"Loaded PyTorch model from {args.checkpoint}")
    
    print("="*60)
    
    # Run inference
    results = []
    
    if args.webcam:
        run_webcam(predictor, args)
    elif args.image:
        result = process_single_image(predictor, args.image, args)
        if result:
            results.append(result)
    elif args.image_dir:
        results = process_directory(predictor, args.image_dir, args)
    
    # Save results
    if results and args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to {output_path}")
    
    # Print summary
    if results:
        print("\n" + "="*60)
        print("Summary")
        print("="*60)
        ages = [r['age'] for r in results]
        male_count = sum(1 for r in results if r['gender'] == 'Male')
        
        print(f"Total processed: {len(results)}")
        print(f"Age range: {min(ages):.1f} - {max(ages):.1f}")
        print(f"Average age: {np.mean(ages):.1f}")
        print(f"Gender distribution: {male_count} Male, {len(results)-male_count} Female")
        print("="*60)


if __name__ == '__main__':
    main()
