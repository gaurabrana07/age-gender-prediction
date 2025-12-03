#!/usr/bin/env python3
"""
ONNX Inference Module.

This module provides inference using ONNX Runtime for
production deployment with optimized performance.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import logging

import numpy as np
import cv2
from PIL import Image

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ONNXPredictor:
    """
    ONNX Runtime predictor for age and gender prediction.
    
    Features:
    - CPU and GPU inference
    - Batch processing
    - Optimized for production
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = 'cpu',
        num_threads: int = 4,
        image_size: int = 224
    ):
        """
        Initialize ONNX predictor.
        
        Args:
            model_path: Path to ONNX model
            device: Device ('cpu' or 'cuda')
            num_threads: Number of CPU threads
            image_size: Input image size
        """
        if not ONNX_AVAILABLE:
            raise ImportError("onnxruntime is required for ONNX inference")
        
        self.model_path = model_path
        self.image_size = image_size
        
        # Configure session options
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = num_threads
        sess_options.inter_op_num_threads = num_threads
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        # Select execution provider
        if device == 'cuda':
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']
        
        # Create inference session
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=providers
        )
        
        # Get input/output info
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_names = [o.name for o in self.session.get_outputs()]
        
        # Normalization parameters (ImageNet)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        
        logger.info(f"ONNX session created with providers: {self.session.get_providers()}")
        logger.info(f"Input: {self.input_name} {self.input_shape}")
        logger.info(f"Outputs: {self.output_names}")
    
    def preprocess(
        self,
        image: Union[np.ndarray, Image.Image, str]
    ) -> np.ndarray:
        """
        Preprocess image for inference.
        
        Args:
            image: Input image
            
        Returns:
            Preprocessed numpy array [1, C, H, W]
        """
        # Load image if path
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            image = np.array(image.convert('RGB'))
        
        # Resize
        image = cv2.resize(image, (self.image_size, self.image_size))
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        
        # Transpose to CHW format
        image = image.transpose(2, 0, 1)
        
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image.astype(np.float32)
    
    def predict(
        self,
        image: Union[np.ndarray, Image.Image, str]
    ) -> Dict:
        """
        Make prediction on single image.
        
        Args:
            image: Input image
            
        Returns:
            Prediction dictionary
        """
        # Preprocess
        input_data = self.preprocess(image)
        
        # Run inference
        outputs = self.session.run(
            self.output_names,
            {self.input_name: input_data}
        )
        
        # Parse outputs
        age = float(outputs[0][0])
        gender_logits = outputs[1][0]
        
        # Softmax for probabilities
        gender_probs = self._softmax(gender_logits)
        gender = int(np.argmax(gender_probs))
        
        return {
            'age': round(age, 1),
            'gender': 'Male' if gender == 0 else 'Female',
            'gender_id': gender,
            'gender_confidence': round(float(gender_probs[gender]) * 100, 1),
            'gender_probabilities': {
                'male': round(float(gender_probs[0]) * 100, 1),
                'female': round(float(gender_probs[1]) * 100, 1)
            }
        }
    
    def predict_batch(
        self,
        images: List[Union[np.ndarray, Image.Image, str]]
    ) -> List[Dict]:
        """
        Make predictions on batch of images.
        
        Args:
            images: List of input images
            
        Returns:
            List of prediction dictionaries
        """
        # Preprocess all images
        batch = np.concatenate(
            [self.preprocess(img) for img in images],
            axis=0
        )
        
        # Run inference
        outputs = self.session.run(
            self.output_names,
            {self.input_name: batch}
        )
        
        # Parse outputs
        ages = outputs[0]
        gender_logits = outputs[1]
        
        results = []
        for i in range(len(images)):
            age = float(ages[i])
            probs = self._softmax(gender_logits[i])
            gender = int(np.argmax(probs))
            
            results.append({
                'age': round(age, 1),
                'gender': 'Male' if gender == 0 else 'Female',
                'gender_id': gender,
                'gender_confidence': round(float(probs[gender]) * 100, 1)
            })
        
        return results
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()
    
    def benchmark(
        self,
        num_runs: int = 100,
        batch_size: int = 1
    ) -> Dict:
        """
        Benchmark inference speed.
        
        Args:
            num_runs: Number of benchmark runs
            batch_size: Batch size for benchmark
            
        Returns:
            Benchmark results
        """
        import time
        
        # Create dummy input
        dummy_input = np.random.randn(
            batch_size, 3, self.image_size, self.image_size
        ).astype(np.float32)
        
        # Warmup
        for _ in range(10):
            self.session.run(self.output_names, {self.input_name: dummy_input})
        
        # Benchmark
        times = []
        for _ in range(num_runs):
            start = time.perf_counter()
            self.session.run(self.output_names, {self.input_name: dummy_input})
            times.append(time.perf_counter() - start)
        
        times = np.array(times) * 1000  # Convert to ms
        
        return {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'fps': float(1000 / np.mean(times)),
            'batch_size': batch_size,
            'num_runs': num_runs
        }


def run_onnx_inference(
    model_path: str,
    image_path: str,
    device: str = 'cpu'
) -> Dict:
    """
    Run ONNX inference on an image.
    
    Args:
        model_path: Path to ONNX model
        image_path: Path to input image
        device: Device to use
        
    Returns:
        Prediction dictionary
    """
    predictor = ONNXPredictor(model_path, device=device)
    return predictor.predict(image_path)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ONNX inference")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to ONNX model")
    parser.add_argument("--image", type=str, help="Path to image")
    parser.add_argument("--device", type=str, default="cpu",
                        choices=["cpu", "cuda"])
    parser.add_argument("--benchmark", action="store_true",
                        help="Run benchmark")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Batch size for benchmark")
    
    args = parser.parse_args()
    
    predictor = ONNXPredictor(args.model, device=args.device)
    
    if args.benchmark:
        print("\nRunning benchmark...")
        results = predictor.benchmark(num_runs=100, batch_size=args.batch_size)
        print(f"\nBenchmark Results (batch_size={args.batch_size}):")
        print(f"  Mean: {results['mean_ms']:.2f} ms")
        print(f"  Std: {results['std_ms']:.2f} ms")
        print(f"  Min: {results['min_ms']:.2f} ms")
        print(f"  Max: {results['max_ms']:.2f} ms")
        print(f"  FPS: {results['fps']:.1f}")
    
    if args.image:
        print(f"\nProcessing image: {args.image}")
        result = predictor.predict(args.image)
        print(f"\nPrediction:")
        print(f"  Age: {result['age']} years")
        print(f"  Gender: {result['gender']} ({result['gender_confidence']}%)")
