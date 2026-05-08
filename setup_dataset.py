"""
Setup script to create the required dataset directory structure.
Run this script once to create all necessary folders.
"""

import os
from pathlib import Path

def create_dataset_structure(base_path='dataset'):
    """
    Create the required dataset directory structure for YOLOv8 classification.
    
    Args:
        base_path (str): Base directory path for the dataset
    """
    
    # Define directory structure
    dirs = [
        f'{base_path}/train/crack',
        f'{base_path}/train/normal',
        f'{base_path}/val/crack',
        f'{base_path}/val/normal',
    ]
    
    print("=" * 60)
    print("Creating Dataset Directory Structure")
    print("=" * 60)
    
    for dir_path in dirs:
        try:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
            print(f"✓ Created: {dir_path}")
        except Exception as e:
            print(f"✗ Failed to create {dir_path}: {e}")
    
    print("\n" + "=" * 60)
    print("Directory Structure Created Successfully!")
    print("=" * 60)
    print("\nNext Steps:")
    print("1. Place training images in:")
    print(f"   - {base_path}/train/crack/     (crack images)")
    print(f"   - {base_path}/train/normal/    (normal images)")
    print("\n2. Place validation images in:")
    print(f"   - {base_path}/val/crack/       (crack images)")
    print(f"   - {base_path}/val/normal/      (normal images)")
    print("\n3. Then run: python train.py")
    print("=" * 60)

if __name__ == "__main__":
    create_dataset_structure()
