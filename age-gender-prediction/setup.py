#!/usr/bin/env python3
"""
Setup script for Age & Gender Prediction System.
This script handles project initialization, environment setup, and dependency installation.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


def create_directory_structure():
    """Create the complete project directory structure."""
    base_path = Path(__file__).parent
    
    directories = [
        "data/raw",
        "data/processed",
        "data/processed/train",
        "data/processed/val",
        "data/processed/test",
        "src/data",
        "src/models",
        "src/train",
        "src/inference",
        "src/utils",
        "notebooks",
        "webapp/backend",
        "webapp/frontend",
        "webapp/frontend/src",
        "webapp/frontend/src/components",
        "webapp/frontend/src/hooks",
        "webapp/frontend/src/styles",
        "webapp/frontend/public",
        "exports",
        "checkpoints",
        "logs",
    ]
    
    for directory in directories:
        dir_path = base_path / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {directory}")
    
    # Create __init__.py files for Python packages
    python_packages = [
        "src",
        "src/data",
        "src/models",
        "src/train",
        "src/inference",
        "src/utils",
    ]
    
    for package in python_packages:
        init_file = base_path / package / "__init__.py"
        if not init_file.exists():
            init_file.touch()
            print(f"✓ Created: {package}/__init__.py")
    
    print("\n✅ Directory structure created successfully!")


def install_dependencies():
    """Install Python dependencies from requirements.txt."""
    print("\n📦 Installing Python dependencies...")
    
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            check=True
        )
        print("\n✅ Dependencies installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error installing dependencies: {e}")
        sys.exit(1)


def check_gpu():
    """Check if GPU is available for training."""
    print("\n🔍 Checking GPU availability...")
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"✅ GPU available: {gpu_name} ({gpu_memory:.1f} GB)")
        else:
            print("⚠️ No GPU detected. Training will use CPU (slower).")
    except ImportError:
        print("⚠️ PyTorch not installed yet. Run setup with --install first.")


def download_sample_data():
    """Download a small sample dataset for testing."""
    print("\n📥 Downloading sample data...")
    print("Note: Full dataset download requires manual setup. See README.md")
    print("Sample data will be created for testing purposes.")
    
    # Create sample metadata for testing
    import random
    
    base_path = Path(__file__).parent
    sample_data = []
    
    for i in range(100):
        sample_data.append({
            "filename": f"sample_{i:04d}.jpg",
            "age": random.randint(1, 100),
            "gender": random.choice([0, 1]),
            "race": random.choice([0, 1, 2, 3, 4]),
            "source": "sample"
        })
    
    # Save sample metadata
    import json
    metadata_path = base_path / "data" / "processed" / "sample_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(sample_data, f, indent=2)
    
    print(f"✅ Sample metadata created: {metadata_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Setup script for Age & Gender Prediction System"
    )
    parser.add_argument(
        "--install", action="store_true",
        help="Install Python dependencies"
    )
    parser.add_argument(
        "--check-gpu", action="store_true",
        help="Check GPU availability"
    )
    parser.add_argument(
        "--sample-data", action="store_true",
        help="Download sample data for testing"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Run all setup steps"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🚀 Age & Gender Prediction System - Setup")
    print("=" * 60)
    
    # Always create directory structure
    create_directory_structure()
    
    if args.all or args.install:
        install_dependencies()
    
    if args.all or args.check_gpu:
        check_gpu()
    
    if args.all or args.sample_data:
        download_sample_data()
    
    print("\n" + "=" * 60)
    print("✅ Setup complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Download datasets (see README.md)")
    print("2. Run preprocessing: python src/data/dataset_builder.py")
    print("3. Start training: python src/train/train.py")
    print("4. Launch demo: python webapp/backend/main.py")


if __name__ == "__main__":
    main()
