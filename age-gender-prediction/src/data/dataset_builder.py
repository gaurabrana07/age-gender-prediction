#!/usr/bin/env python3
"""
Dataset Builder Module.

This module handles downloading, processing, and building datasets
for the Age & Gender Prediction System. Supports UTKFace and FairFace datasets.
"""

import os
import re
import json
import shutil
import requests
import zipfile
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

import pandas as pd
import numpy as np
from PIL import Image

from face_alignment import FaceAligner, process_dataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Dataset URLs and configurations
DATASET_CONFIGS = {
    'utkface': {
        'url': 'https://drive.google.com/uc?id=0BxYys69jI14kYVM3aVhKS1VhRUk',
        'filename': 'UTKFace.tar.gz',
        'description': 'UTKFace dataset with age, gender, and race labels',
        'label_pattern': r'^(\d+)_(\d)_(\d)_.*\.(jpg|png)$'
    },
    'fairface': {
        'train_url': 'https://drive.google.com/uc?id=1Z1RqRo0_JiavaZw2yzZG6WETdZQ8qX86',
        'val_url': 'https://drive.google.com/uc?id=1k8Smqn6j0fQ_4plJB24IIj8m_k_kMuaL',
        'labels_url': 'https://drive.google.com/uc?id=1i1L3Yqwaio7YSOCj7ftgk8ZZchPG7dmH',
        'description': 'FairFace dataset with balanced demographics'
    }
}

# Gender mapping
GENDER_MAP = {
    0: 'male',
    1: 'female',
    'male': 0,
    'Male': 0,
    'female': 1,
    'Female': 1
}

# Race mapping (for fairness analysis)
RACE_MAP = {
    0: 'white',
    1: 'black',
    2: 'asian',
    3: 'indian',
    4: 'other',
    'White': 0,
    'Black': 1,
    'East Asian': 2,
    'Southeast Asian': 2,
    'Indian': 3,
    'Middle Eastern': 4,
    'Latino_Hispanic': 4
}

# Age bucket mapping for stratified split
AGE_BUCKETS = [
    (0, 5, '0-5'),
    (6, 12, '6-12'),
    (13, 19, '13-19'),
    (20, 30, '20-30'),
    (31, 45, '31-45'),
    (46, 60, '46-60'),
    (61, 80, '61-80'),
    (81, 120, '81+')
]


def get_age_bucket(age: int) -> str:
    """Get age bucket label for an age value."""
    for min_age, max_age, label in AGE_BUCKETS:
        if min_age <= age <= max_age:
            return label
    return '81+'


class DatasetDownloader:
    """Download and extract datasets."""
    
    def __init__(self, data_dir: Union[str, Path]):
        """
        Initialize the downloader.
        
        Args:
            data_dir: Base data directory
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / 'raw'
        self.raw_dir.mkdir(parents=True, exist_ok=True)
    
    def download_file(
        self,
        url: str,
        filename: str,
        chunk_size: int = 8192
    ) -> Path:
        """
        Download a file with progress bar.
        
        Args:
            url: URL to download
            filename: Output filename
            chunk_size: Download chunk size
            
        Returns:
            Path to downloaded file
        """
        output_path = self.raw_dir / filename
        
        if output_path.exists():
            logger.info(f"File already exists: {output_path}")
            return output_path
        
        logger.info(f"Downloading {filename}...")
        
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(output_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        f.write(chunk)
                        pbar.update(len(chunk))
            
            logger.info(f"Downloaded: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Download failed: {e}")
            if output_path.exists():
                output_path.unlink()
            raise
    
    def extract_archive(
        self,
        archive_path: Path,
        extract_dir: Optional[Path] = None
    ) -> Path:
        """
        Extract an archive file.
        
        Args:
            archive_path: Path to archive
            extract_dir: Extraction directory
            
        Returns:
            Path to extracted directory
        """
        if extract_dir is None:
            extract_dir = archive_path.parent / archive_path.stem.replace('.tar', '')
        
        if extract_dir.exists():
            logger.info(f"Already extracted: {extract_dir}")
            return extract_dir
        
        logger.info(f"Extracting {archive_path}...")
        
        if archive_path.suffix == '.zip':
            with zipfile.ZipFile(archive_path, 'r') as zf:
                zf.extractall(extract_dir)
        elif archive_path.suffix in ['.tar', '.gz', '.tgz']:
            with tarfile.open(archive_path, 'r:*') as tf:
                tf.extractall(extract_dir)
        else:
            raise ValueError(f"Unknown archive format: {archive_path.suffix}")
        
        logger.info(f"Extracted to: {extract_dir}")
        return extract_dir
    
    def download_utkface(self) -> Path:
        """
        Download and extract UTKFace dataset.
        
        Note: Due to Google Drive limitations, manual download may be required.
        Visit: https://susanqq.github.io/UTKFace/
        
        Returns:
            Path to extracted dataset
        """
        logger.info("Note: UTKFace requires manual download from Google Drive")
        logger.info("Please download from: https://susanqq.github.io/UTKFace/")
        logger.info(f"Extract to: {self.raw_dir / 'UTKFace'}")
        
        # Return expected path
        return self.raw_dir / 'UTKFace'
    
    def download_fairface(self) -> Path:
        """
        Download and extract FairFace dataset.
        
        Note: Due to Google Drive limitations, manual download may be required.
        Visit: https://github.com/joojs/fairface
        
        Returns:
            Path to extracted dataset
        """
        logger.info("Note: FairFace requires manual download from Google Drive")
        logger.info("Please download from: https://github.com/joojs/fairface")
        logger.info(f"Extract to: {self.raw_dir / 'fairface'}")
        
        return self.raw_dir / 'fairface'


class UTKFaceParser:
    """Parse UTKFace dataset labels from filenames."""
    
    def __init__(self, data_dir: Union[str, Path]):
        """
        Initialize the parser.
        
        Args:
            data_dir: Path to UTKFace directory
        """
        self.data_dir = Path(data_dir)
        # Pattern: age_gender_race_timestamp.jpg
        self.pattern = re.compile(r'^(\d+)_(\d)_(\d)_(\d+)\.(jpg|png|jpeg)$', re.IGNORECASE)
    
    def parse_filename(self, filename: str) -> Optional[Dict]:
        """
        Parse labels from UTKFace filename.
        
        Args:
            filename: Image filename
            
        Returns:
            Dictionary with age, gender, race or None if parsing fails
        """
        match = self.pattern.match(filename)
        if match:
            age, gender, race, timestamp, ext = match.groups()
            return {
                'filename': filename,
                'age': int(age),
                'gender': int(gender),
                'race': int(race),
                'source': 'utkface'
            }
        return None
    
    def parse_all(self) -> pd.DataFrame:
        """
        Parse all images in the dataset.
        
        Returns:
            DataFrame with all parsed labels
        """
        records = []
        
        # Find all image files
        image_extensions = {'.jpg', '.jpeg', '.png'}
        
        for img_path in self.data_dir.rglob('*'):
            if img_path.suffix.lower() in image_extensions:
                result = self.parse_filename(img_path.name)
                if result:
                    result['filepath'] = str(img_path)
                    records.append(result)
        
        df = pd.DataFrame(records)
        logger.info(f"Parsed {len(df)} images from UTKFace")
        return df


class FairFaceParser:
    """Parse FairFace dataset from CSV labels."""
    
    def __init__(self, data_dir: Union[str, Path]):
        """
        Initialize the parser.
        
        Args:
            data_dir: Path to FairFace directory
        """
        self.data_dir = Path(data_dir)
    
    def parse_labels_csv(self, csv_path: Union[str, Path]) -> pd.DataFrame:
        """
        Parse FairFace labels CSV file.
        
        Args:
            csv_path: Path to labels CSV
            
        Returns:
            DataFrame with parsed labels
        """
        df = pd.read_csv(csv_path)
        
        # Map age ranges to center values
        age_map = {
            '0-2': 1,
            '3-9': 6,
            '10-19': 15,
            '20-29': 25,
            '30-39': 35,
            '40-49': 45,
            '50-59': 55,
            '60-69': 65,
            'more than 70': 75
        }
        
        # Process labels
        records = []
        for _, row in df.iterrows():
            filename = row['file']
            filepath = self.data_dir / filename
            
            if filepath.exists():
                records.append({
                    'filename': filename,
                    'filepath': str(filepath),
                    'age': age_map.get(row['age'], 30),
                    'gender': GENDER_MAP.get(row['gender'], 0),
                    'race': RACE_MAP.get(row['race'], 4),
                    'source': 'fairface'
                })
        
        result_df = pd.DataFrame(records)
        logger.info(f"Parsed {len(result_df)} images from FairFace")
        return result_df


class DatasetBuilder:
    """
    Build and process the complete dataset.
    
    This class combines multiple data sources, processes faces,
    and creates train/val/test splits.
    """
    
    def __init__(
        self,
        data_dir: Union[str, Path],
        image_size: int = 224,
        process_faces: bool = True
    ):
        """
        Initialize the dataset builder.
        
        Args:
            data_dir: Base data directory
            image_size: Target image size
            process_faces: Whether to detect and align faces
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / 'raw'
        self.processed_dir = self.data_dir / 'processed'
        self.image_size = image_size
        self.process_faces = process_faces
        
        # Create directories
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize face aligner
        if process_faces:
            self.aligner = FaceAligner(image_size=image_size)
    
    def build_metadata(self) -> pd.DataFrame:
        """
        Build metadata from all available datasets.
        
        Returns:
            Combined DataFrame with all metadata
        """
        dfs = []
        
        # Parse UTKFace
        utkface_dir = self.raw_dir / 'UTKFace'
        if utkface_dir.exists():
            parser = UTKFaceParser(utkface_dir)
            df = parser.parse_all()
            if len(df) > 0:
                dfs.append(df)
        
        # Parse FairFace
        fairface_dir = self.raw_dir / 'fairface'
        if fairface_dir.exists():
            # Check for labels file
            for csv_name in ['fairface_label_train.csv', 'fairface_label_val.csv']:
                csv_path = fairface_dir / csv_name
                if csv_path.exists():
                    parser = FairFaceParser(fairface_dir)
                    df = parser.parse_labels_csv(csv_path)
                    if len(df) > 0:
                        dfs.append(df)
        
        if not dfs:
            logger.warning("No datasets found. Creating sample data.")
            return self._create_sample_metadata()
        
        # Combine all
        combined = pd.concat(dfs, ignore_index=True)
        
        # Add age bucket
        combined['age_bucket'] = combined['age'].apply(get_age_bucket)
        
        # Filter invalid ages
        combined = combined[(combined['age'] >= 0) & (combined['age'] <= 120)]
        
        logger.info(f"Total samples: {len(combined)}")
        logger.info(f"Age range: {combined['age'].min()} - {combined['age'].max()}")
        logger.info(f"Gender distribution:\n{combined['gender'].value_counts()}")
        
        return combined
    
    def _create_sample_metadata(self) -> pd.DataFrame:
        """Create sample metadata for testing."""
        np.random.seed(42)
        n_samples = 1000
        
        records = []
        for i in range(n_samples):
            records.append({
                'filename': f'sample_{i:04d}.jpg',
                'filepath': f'data/processed/sample_{i:04d}.jpg',
                'age': np.random.randint(1, 80),
                'gender': np.random.randint(0, 2),
                'race': np.random.randint(0, 5),
                'source': 'sample'
            })
        
        df = pd.DataFrame(records)
        df['age_bucket'] = df['age'].apply(get_age_bucket)
        
        return df
    
    def process_images(
        self,
        metadata: pd.DataFrame,
        output_dir: Optional[Path] = None,
        num_workers: int = 4
    ) -> pd.DataFrame:
        """
        Process all images (face detection and alignment).
        
        Args:
            metadata: DataFrame with image metadata
            output_dir: Output directory for processed images
            num_workers: Number of parallel workers
            
        Returns:
            Updated metadata with processed image paths
        """
        if output_dir is None:
            output_dir = self.processed_dir / 'images'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if not self.process_faces:
            logger.info("Face processing disabled. Copying images directly.")
            return metadata
        
        processed_paths = []
        failed_indices = []
        
        logger.info(f"Processing {len(metadata)} images...")
        
        for idx, row in tqdm(metadata.iterrows(), total=len(metadata)):
            src_path = Path(row['filepath'])
            dst_path = output_dir / f"{idx:06d}.jpg"
            
            try:
                if src_path.exists():
                    # Process face
                    face = self.aligner.process_image(src_path)
                    
                    if face is not None:
                        # Save processed face
                        img = Image.fromarray(face)
                        img.save(dst_path, 'JPEG', quality=95)
                        processed_paths.append(str(dst_path))
                    else:
                        # Face detection failed - copy original
                        shutil.copy(src_path, dst_path)
                        processed_paths.append(str(dst_path))
                else:
                    processed_paths.append(None)
                    failed_indices.append(idx)
                    
            except Exception as e:
                logger.error(f"Error processing {src_path}: {e}")
                processed_paths.append(None)
                failed_indices.append(idx)
        
        # Update metadata
        metadata = metadata.copy()
        metadata['processed_path'] = processed_paths
        
        # Remove failed samples
        metadata = metadata.dropna(subset=['processed_path'])
        
        logger.info(f"Processed {len(metadata)} images successfully")
        logger.info(f"Failed: {len(failed_indices)} images")
        
        return metadata
    
    def save_metadata(self, metadata: pd.DataFrame, filename: str = 'metadata.csv'):
        """Save metadata to CSV."""
        output_path = self.processed_dir / filename
        metadata.to_csv(output_path, index=False)
        logger.info(f"Saved metadata to {output_path}")
    
    def build(self) -> pd.DataFrame:
        """
        Build the complete dataset.
        
        Returns:
            Complete metadata DataFrame
        """
        logger.info("Building dataset...")
        
        # Build metadata
        metadata = self.build_metadata()
        
        # Process images
        if self.process_faces and 'filepath' in metadata.columns:
            metadata = self.process_images(metadata)
        
        # Save metadata
        self.save_metadata(metadata)
        
        logger.info("Dataset build complete!")
        return metadata


def main():
    """Main function to build the dataset."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Build Age-Gender dataset")
    parser.add_argument("--data-dir", type=str, default="data",
                        help="Data directory")
    parser.add_argument("--image-size", type=int, default=224,
                        help="Target image size")
    parser.add_argument("--no-process", action="store_true",
                        help="Skip face processing")
    parser.add_argument("--download", action="store_true",
                        help="Download datasets")
    
    args = parser.parse_args()
    
    # Download if requested
    if args.download:
        downloader = DatasetDownloader(args.data_dir)
        downloader.download_utkface()
        downloader.download_fairface()
    
    # Build dataset
    builder = DatasetBuilder(
        data_dir=args.data_dir,
        image_size=args.image_size,
        process_faces=not args.no_process
    )
    
    metadata = builder.build()
    
    print(f"\nDataset Statistics:")
    print(f"  Total samples: {len(metadata)}")
    print(f"  Age range: {metadata['age'].min()} - {metadata['age'].max()}")
    print(f"\nGender distribution:")
    print(metadata['gender'].value_counts())
    print(f"\nAge bucket distribution:")
    print(metadata['age_bucket'].value_counts().sort_index())


if __name__ == "__main__":
    main()
