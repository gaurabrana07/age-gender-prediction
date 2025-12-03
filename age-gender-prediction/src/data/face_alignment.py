#!/usr/bin/env python3
"""
Face Alignment Module using MTCNN.

This module provides face detection and alignment functionality
using the MTCNN (Multi-task Cascaded Convolutional Networks) detector.
Faces are cropped, aligned, and resized to a standard size.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List, Union
import logging
from PIL import Image

try:
    from facenet_pytorch import MTCNN
    MTCNN_AVAILABLE = True
except ImportError:
    MTCNN_AVAILABLE = False
    logging.warning("facenet-pytorch not installed. Using OpenCV fallback.")

import torch

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FaceAligner:
    """
    Face detection and alignment using MTCNN.
    
    This class handles:
    - Face detection in images
    - Face alignment based on eye positions
    - Face cropping with margin
    - Resizing to standard dimensions
    """
    
    def __init__(
        self,
        image_size: int = 224,
        margin: int = 40,
        min_face_size: int = 20,
        thresholds: Tuple[float, float, float] = (0.6, 0.7, 0.7),
        device: Optional[str] = None
    ):
        """
        Initialize the FaceAligner.
        
        Args:
            image_size: Output image size (square)
            margin: Margin to add around detected face
            min_face_size: Minimum face size to detect
            thresholds: MTCNN detection thresholds
            device: Device to run MTCNN on ('cuda' or 'cpu')
        """
        self.image_size = image_size
        self.margin = margin
        self.min_face_size = min_face_size
        
        # Set device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        # Initialize MTCNN
        if MTCNN_AVAILABLE:
            self.mtcnn = MTCNN(
                image_size=image_size,
                margin=margin,
                min_face_size=min_face_size,
                thresholds=list(thresholds),
                factor=0.709,
                post_process=True,
                device=self.device,
                keep_all=True  # Detect all faces
            )
            logger.info(f"MTCNN initialized on {self.device}")
        else:
            self.mtcnn = None
            # Load OpenCV face detector as fallback
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            logger.info("Using OpenCV Haar Cascade fallback")
    
    def detect_faces(
        self,
        image: Union[np.ndarray, Image.Image]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Detect faces in an image.
        
        Args:
            image: Input image (numpy array BGR or PIL Image)
            
        Returns:
            Tuple of (boxes, probs, landmarks) or (None, None, None) if no faces
        """
        # Convert to PIL Image if numpy array
        if isinstance(image, np.ndarray):
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
        
        if self.mtcnn is not None:
            try:
                boxes, probs, landmarks = self.mtcnn.detect(image, landmarks=True)
                return boxes, probs, landmarks
            except Exception as e:
                logger.error(f"MTCNN detection error: {e}")
                return None, None, None
        else:
            # OpenCV fallback
            img_array = np.array(image)
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            
            if len(faces) == 0:
                return None, None, None
            
            boxes = []
            for (x, y, w, h) in faces:
                boxes.append([x, y, x + w, y + h])
            
            return np.array(boxes), np.ones(len(boxes)), None
    
    def align_face(
        self,
        image: Union[np.ndarray, Image.Image],
        landmarks: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        """
        Align a face based on eye positions.
        
        Args:
            image: Input image containing a face
            landmarks: Facial landmarks (5 points: left_eye, right_eye, nose, left_mouth, right_mouth)
            
        Returns:
            Aligned face image or None if alignment fails
        """
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        if landmarks is None or len(landmarks) < 2:
            return image
        
        # Get eye positions (first two landmarks)
        left_eye = landmarks[0]
        right_eye = landmarks[1]
        
        # Calculate angle between eyes
        dY = right_eye[1] - left_eye[1]
        dX = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dY, dX))
        
        # Calculate center point between eyes
        eye_center = (
            (left_eye[0] + right_eye[0]) / 2,
            (left_eye[1] + right_eye[1]) / 2
        )
        
        # Get rotation matrix
        M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
        
        # Apply rotation
        h, w = image.shape[:2]
        aligned = cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        
        return aligned
    
    def crop_face(
        self,
        image: Union[np.ndarray, Image.Image],
        box: np.ndarray,
        margin_factor: float = 0.2
    ) -> np.ndarray:
        """
        Crop a face from an image with margin.
        
        Args:
            image: Input image
            box: Face bounding box [x1, y1, x2, y2]
            margin_factor: Factor to expand the box
            
        Returns:
            Cropped face image
        """
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        h, w = image.shape[:2]
        x1, y1, x2, y2 = box
        
        # Calculate box dimensions
        box_w = x2 - x1
        box_h = y2 - y1
        
        # Add margin
        margin_w = int(box_w * margin_factor)
        margin_h = int(box_h * margin_factor)
        
        # Expand box with margin
        x1 = max(0, int(x1 - margin_w))
        y1 = max(0, int(y1 - margin_h))
        x2 = min(w, int(x2 + margin_w))
        y2 = min(h, int(y2 + margin_h))
        
        # Crop
        face = image[y1:y2, x1:x2]
        
        return face
    
    def process_image(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
        return_all_faces: bool = False
    ) -> Union[Optional[np.ndarray], List[np.ndarray]]:
        """
        Process an image to detect, align, and crop faces.
        
        Args:
            image: Input image (array, PIL Image, or file path)
            return_all_faces: If True, return all detected faces
            
        Returns:
            Processed face(s) resized to target size
        """
        # Load image if path
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        
        # Convert to numpy for processing
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image.copy()
            if len(img_array.shape) == 2:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
            elif img_array.shape[2] == 4:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_BGRA2RGB)
        
        # Detect faces
        boxes, probs, landmarks = self.detect_faces(image)
        
        if boxes is None or len(boxes) == 0:
            logger.warning("No faces detected")
            return [] if return_all_faces else None
        
        processed_faces = []
        
        for i, box in enumerate(boxes):
            # Get landmarks for this face
            face_landmarks = landmarks[i] if landmarks is not None else None
            
            # Align face
            if face_landmarks is not None:
                aligned = self.align_face(img_array, face_landmarks)
            else:
                aligned = img_array
            
            # Crop face
            cropped = self.crop_face(aligned, box)
            
            # Resize to target size
            if cropped.size > 0:
                resized = cv2.resize(
                    cropped,
                    (self.image_size, self.image_size),
                    interpolation=cv2.INTER_AREA
                )
                processed_faces.append(resized)
        
        if return_all_faces:
            return processed_faces
        else:
            # Return the largest face (by area)
            if len(processed_faces) == 0:
                return None
            return processed_faces[0]
    
    def process_batch(
        self,
        images: List[Union[np.ndarray, Image.Image, str, Path]]
    ) -> List[Optional[np.ndarray]]:
        """
        Process a batch of images.
        
        Args:
            images: List of input images
            
        Returns:
            List of processed faces (or None for failed detections)
        """
        results = []
        for image in images:
            try:
                result = self.process_image(image, return_all_faces=False)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing image: {e}")
                results.append(None)
        return results


def process_dataset(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    image_size: int = 224,
    skip_existing: bool = True
) -> dict:
    """
    Process all images in a directory.
    
    Args:
        input_dir: Directory containing input images
        output_dir: Directory to save processed faces
        image_size: Output image size
        skip_existing: Skip already processed images
        
    Returns:
        Dictionary with processing statistics
    """
    from tqdm import tqdm
    
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize aligner
    aligner = FaceAligner(image_size=image_size)
    
    # Find all images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    image_files = [
        f for f in input_dir.rglob('*')
        if f.suffix.lower() in image_extensions
    ]
    
    stats = {
        'total': len(image_files),
        'processed': 0,
        'skipped': 0,
        'failed': 0
    }
    
    logger.info(f"Processing {len(image_files)} images...")
    
    for img_path in tqdm(image_files, desc="Processing faces"):
        # Generate output path
        relative_path = img_path.relative_to(input_dir)
        output_path = output_dir / relative_path.with_suffix('.jpg')
        
        # Skip if exists
        if skip_existing and output_path.exists():
            stats['skipped'] += 1
            continue
        
        try:
            # Process image
            face = aligner.process_image(img_path)
            
            if face is not None:
                # Create output directory
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Save face
                if face.shape[2] == 3:
                    face = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(output_path), face)
                stats['processed'] += 1
            else:
                stats['failed'] += 1
                
        except Exception as e:
            logger.error(f"Error processing {img_path}: {e}")
            stats['failed'] += 1
    
    logger.info(f"Processing complete: {stats}")
    return stats


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Face alignment and cropping")
    parser.add_argument("--input", type=str, required=True, help="Input directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--size", type=int, default=224, help="Output image size")
    parser.add_argument("--skip-existing", action="store_true", help="Skip existing files")
    
    args = parser.parse_args()
    
    stats = process_dataset(
        input_dir=args.input,
        output_dir=args.output,
        image_size=args.size,
        skip_existing=args.skip_existing
    )
    
    print(f"\nProcessing Statistics:")
    print(f"  Total: {stats['total']}")
    print(f"  Processed: {stats['processed']}")
    print(f"  Skipped: {stats['skipped']}")
    print(f"  Failed: {stats['failed']}")
