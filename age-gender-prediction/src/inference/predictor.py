#!/usr/bin/env python3
"""
Predictor Module.

This module provides inference functionality with confidence estimation
using Monte Carlo Dropout for uncertainty quantification.
"""

import sys
import base64
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import logging

import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.model import AgeGenderModel, create_model
from src.data.augmentation import get_inference_transforms, get_tta_transforms
from src.data.face_alignment import FaceAligner
from src.inference.gradcam import GradCAM

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgeGenderPredictor:
    """
    Age and Gender Predictor with uncertainty estimation.
    
    Features:
    - Single image and batch prediction
    - Face detection and alignment
    - Monte Carlo Dropout for uncertainty
    - Test-Time Augmentation
    - Grad-CAM visualization
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        model: Optional[nn.Module] = None,
        device: Optional[str] = None,
        image_size: int = 224,
        use_face_detection: bool = True,
        mc_dropout_samples: int = 10,
        enable_gradcam: bool = True
    ):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to model checkpoint
            model: Pre-loaded model (alternative to model_path)
            device: Device to run on
            image_size: Input image size
            use_face_detection: Whether to detect and align faces
            mc_dropout_samples: Number of MC dropout samples
            enable_gradcam: Enable Grad-CAM visualization
        """
        # Set device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        self.image_size = image_size
        self.use_face_detection = use_face_detection
        self.mc_dropout_samples = mc_dropout_samples
        self.enable_gradcam = enable_gradcam
        
        # Load or use provided model
        if model is not None:
            self.model = model.to(self.device)
        elif model_path is not None:
            self.model = self._load_model(model_path)
        else:
            # Create default model
            self.model = create_model(
                backbone='efficientnet_b0',
                pretrained=True,
                device=self.device
            )
        
        self.model.eval()
        
        # Initialize components
        self.transform = get_inference_transforms(image_size=image_size)
        self.tta_transforms = get_tta_transforms(image_size=image_size)
        
        if use_face_detection:
            self.face_aligner = FaceAligner(image_size=image_size)
        else:
            self.face_aligner = None
        
        if enable_gradcam:
            self.gradcam = GradCAM(self.model, use_cuda=(self.device == 'cuda'))
        else:
            self.gradcam = None
        
        logger.info(f"Predictor initialized on {self.device}")
    
    def _load_model(self, model_path: str) -> nn.Module:
        """Load model from checkpoint."""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        model = create_model(
            backbone='efficientnet_b0',
            pretrained=False,
            device=self.device
        )
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        logger.info(f"Loaded model from {model_path}")
        return model
    
    def _preprocess(
        self,
        image: Union[np.ndarray, Image.Image, str]
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Preprocess image for inference.
        
        Args:
            image: Input image (numpy, PIL, or path)
            
        Returns:
            Tuple of (preprocessed tensor, original image array)
        """
        # Load image if path
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        
        # Convert PIL to numpy
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Convert BGR to RGB if needed
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        
        original_image = image.copy()
        
        # Face detection and alignment
        if self.face_aligner is not None:
            face = self.face_aligner.process_image(image)
            if face is not None:
                image = face
        
        # Apply transform
        transformed = self.transform(image=image)
        tensor = transformed['image'].unsqueeze(0)
        
        return tensor.to(self.device), original_image
    
    def predict(
        self,
        image: Union[np.ndarray, Image.Image, str],
        return_confidence: bool = True,
        return_gradcam: bool = False
    ) -> Dict:
        """
        Make prediction on a single image.
        
        Args:
            image: Input image
            return_confidence: Include confidence scores
            return_gradcam: Include Grad-CAM heatmaps
            
        Returns:
            Dictionary with predictions
        """
        # Preprocess
        tensor, original_image = self._preprocess(image)
        
        # Forward pass
        with torch.no_grad():
            outputs = self.model(tensor)
        
        # Get predictions
        age = outputs['age'].item()
        gender_probs = F.softmax(outputs['gender'], dim=1).squeeze()
        gender = gender_probs.argmax().item()
        gender_confidence = gender_probs.max().item()
        
        result = {
            'age': round(age, 1),
            'gender': 'Male' if gender == 0 else 'Female',
            'gender_id': gender,
            'gender_confidence': round(gender_confidence * 100, 1)
        }
        
        # Add uncertainty estimation
        if return_confidence:
            age_uncertainty = self._estimate_age_uncertainty(tensor)
            result['age_uncertainty'] = round(age_uncertainty, 2)
            result['gender_probabilities'] = {
                'male': round(gender_probs[0].item() * 100, 1),
                'female': round(gender_probs[1].item() * 100, 1)
            }
        
        # Add Grad-CAM
        if return_gradcam and self.gradcam is not None:
            age_cam, age_heatmap = self.gradcam(
                tensor, target='age',
                return_heatmap=True,
                original_image=original_image
            )
            gender_cam, gender_heatmap = self.gradcam(
                tensor, target='gender',
                target_class=gender,
                return_heatmap=True,
                original_image=original_image
            )
            
            result['gradcam'] = {
                'age_heatmap': self._encode_image(age_heatmap),
                'gender_heatmap': self._encode_image(gender_heatmap)
            }
        
        return result
    
    def _estimate_age_uncertainty(
        self,
        tensor: torch.Tensor
    ) -> float:
        """
        Estimate age prediction uncertainty using MC Dropout.
        
        Args:
            tensor: Input tensor
            
        Returns:
            Standard deviation of age predictions
        """
        # Enable dropout for MC sampling
        self.model.train()
        
        age_samples = []
        
        with torch.no_grad():
            for _ in range(self.mc_dropout_samples):
                outputs = self.model(tensor)
                age_samples.append(outputs['age'].item())
        
        # Restore eval mode
        self.model.eval()
        
        return float(np.std(age_samples))
    
    def predict_with_tta(
        self,
        image: Union[np.ndarray, Image.Image, str]
    ) -> Dict:
        """
        Make prediction with Test-Time Augmentation.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with averaged predictions
        """
        # Load and preprocess image
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Face detection
        if self.face_aligner is not None:
            face = self.face_aligner.process_image(image)
            if face is not None:
                image = face
        
        age_predictions = []
        gender_predictions = []
        
        # Apply each TTA transform
        with torch.no_grad():
            for transform in self.tta_transforms:
                tensor = transform(image=image)['image'].unsqueeze(0).to(self.device)
                outputs = self.model(tensor)
                
                age_predictions.append(outputs['age'].item())
                gender_predictions.append(
                    F.softmax(outputs['gender'], dim=1).squeeze().cpu().numpy()
                )
        
        # Average predictions
        avg_age = np.mean(age_predictions)
        age_std = np.std(age_predictions)
        avg_gender_probs = np.mean(gender_predictions, axis=0)
        gender = np.argmax(avg_gender_probs)
        
        return {
            'age': round(avg_age, 1),
            'age_uncertainty': round(age_std, 2),
            'gender': 'Male' if gender == 0 else 'Female',
            'gender_id': int(gender),
            'gender_confidence': round(avg_gender_probs[gender] * 100, 1),
            'gender_probabilities': {
                'male': round(avg_gender_probs[0] * 100, 1),
                'female': round(avg_gender_probs[1] * 100, 1)
            }
        }
    
    def predict_batch(
        self,
        images: List[Union[np.ndarray, Image.Image, str]],
        batch_size: int = 32
    ) -> List[Dict]:
        """
        Make predictions on a batch of images.
        
        Args:
            images: List of input images
            batch_size: Batch size for inference
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            
            # Preprocess batch
            tensors = []
            for img in batch_images:
                tensor, _ = self._preprocess(img)
                tensors.append(tensor)
            
            batch_tensor = torch.cat(tensors, dim=0)
            
            # Forward pass
            with torch.no_grad():
                outputs = self.model(batch_tensor)
            
            # Process outputs
            for j in range(len(batch_images)):
                age = outputs['age'][j].item()
                gender_probs = F.softmax(outputs['gender'][j:j+1], dim=1).squeeze()
                gender = gender_probs.argmax().item()
                
                results.append({
                    'age': round(age, 1),
                    'gender': 'Male' if gender == 0 else 'Female',
                    'gender_id': gender,
                    'gender_confidence': round(gender_probs[gender].item() * 100, 1)
                })
        
        return results
    
    def _encode_image(self, image: np.ndarray) -> str:
        """Encode image to base64 string."""
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        pil_image = Image.fromarray(image)
        buffer = BytesIO()
        pil_image.save(buffer, format='JPEG', quality=85)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    def process_video_frame(
        self,
        frame: np.ndarray,
        return_gradcam: bool = False
    ) -> Dict:
        """
        Process a video frame.
        
        Optimized for real-time processing.
        
        Args:
            frame: Video frame (BGR format from OpenCV)
            return_gradcam: Include Grad-CAM visualization
            
        Returns:
            Prediction dictionary
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        return self.predict(
            frame_rgb,
            return_confidence=True,
            return_gradcam=return_gradcam
        )
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        return {
            'device': self.device,
            'image_size': self.image_size,
            'use_face_detection': self.use_face_detection,
            'mc_dropout_samples': self.mc_dropout_samples,
            'model_size_mb': sum(
                p.numel() * p.element_size() for p in self.model.parameters()
            ) / 1024 / 1024
        }


def create_predictor(
    model_path: Optional[str] = None,
    device: Optional[str] = None,
    **kwargs
) -> AgeGenderPredictor:
    """
    Factory function to create predictor.
    
    Args:
        model_path: Path to model checkpoint
        device: Device to use
        **kwargs: Additional arguments
        
    Returns:
        Initialized predictor
    """
    return AgeGenderPredictor(
        model_path=model_path,
        device=device,
        **kwargs
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run age-gender prediction")
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    parser.add_argument("--model", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--device", type=str, default=None, help="Device to use")
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM")
    
    args = parser.parse_args()
    
    # Create predictor
    predictor = create_predictor(
        model_path=args.model,
        device=args.device
    )
    
    # Make prediction
    result = predictor.predict(
        args.image,
        return_confidence=True,
        return_gradcam=args.gradcam
    )
    
    print("\nPrediction Result:")
    print(f"  Age: {result['age']} ± {result.get('age_uncertainty', 'N/A')} years")
    print(f"  Gender: {result['gender']} ({result['gender_confidence']}% confidence)")
    
    if 'gender_probabilities' in result:
        print(f"  Male probability: {result['gender_probabilities']['male']}%")
        print(f"  Female probability: {result['gender_probabilities']['female']}%")
