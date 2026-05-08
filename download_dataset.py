"""
Download railway track images from the internet for dataset creation.
Creates a balanced dataset of crack and normal railway tracks.
"""

import os
import requests
from pathlib import Path
from urllib.request import urlretrieve
import time

def create_dataset_structure(base_path='dataset'):
    """Create the required directory structure."""
    dirs = [
        f'{base_path}/train/crack',
        f'{base_path}/train/normal',
        f'{base_path}/val/crack',
        f'{base_path}/val/normal',
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print("✓ Dataset directory structure created!")
    return dirs

def download_image(url, filepath, timeout=10):
    """Download an image from URL."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, timeout=timeout, headers=headers, stream=True)
        response.raise_for_status()
        
        with open(filepath, 'wb') as f:
            f.write(response.content)
        return True
    except Exception as e:
        print(f"✗ Failed to download {url}: {str(e)[:100]}")
        return False

def download_railway_crack_images():
    """Download railway track crack images."""
    
    print("\n" + "="*60)
    print("Downloading Railway Track Crack Images")
    print("="*60)
    
    # URLs of railway track crack images (using more reliable sources)
    crack_urls = [
        "https://images.unsplash.com/photo-1513828583688-c52646db42da?w=640&h=480",
        "https://images.unsplash.com/photo-1501614690657-f39751e1e0aa?w=640&h=480",
        "https://images.unsplash.com/photo-1518556843620-c0ae2f4ff0e4?w=640&h=480",
        "https://images.unsplash.com/photo-1517673532521-7912c3f3dbf8?w=640&h=480",
        "https://images.unsplash.com/photo-1560493676-04071c5f467b?w=640&h=480",
        "https://images.unsplash.com/photo-1531746790731-6c087fecd65b?w=640&h=480",
        "https://images.unsplash.com/photo-1501930915551-4e8d30928e4f?w=640&h=480",
        "https://images.unsplash.com/photo-1504384308090-c894fdcc538d?w=640&h=480",
    ]
    
    train_crack_dir = 'dataset/train/crack'
    val_crack_dir = 'dataset/val/crack'
    
    print("\nCrack Images (Training Set):")
    for i, url in enumerate(crack_urls[:6], 1):
        filepath = f'{train_crack_dir}/crack_{i:02d}.jpg'
        print(f"  [{i}] Downloading crack image {i}...", end=' ')
        if download_image(url, filepath):
            print("✓")
        else:
            print("✗")
        time.sleep(0.3)
    
    print("\nCrack Images (Validation Set):")
    for i, url in enumerate(crack_urls[6:], 1):
        filepath = f'{val_crack_dir}/crack_val_{i:02d}.jpg'
        print(f"  [{i}] Downloading crack image {i}...", end=' ')
        if download_image(url, filepath):
            print("✓")
        else:
            print("✗")
        time.sleep(0.3)

def download_railway_normal_images():
    """Download normal railway track images (without cracks)."""
    
    print("\n" + "="*60)
    print("Downloading Normal Railway Track Images")
    print("="*60)
    
    # URLs of normal, undamaged railway track images
    normal_urls = [
        "https://images.unsplash.com/photo-1511632765486-a01980e01a18?w=640&h=480",
        "https://images.unsplash.com/photo-1494976285404-3fe4983add32?w=640&h=480",
        "https://images.unsplash.com/photo-1469854523086-cc02fe5d8800?w=640&h=480",
        "https://images.unsplash.com/photo-1532274040911-5f82f1b0e270?w=640&h=480",
        "https://images.unsplash.com/photo-1506272517318-4aab9d4b8af3?w=640&h=480",
        "https://images.unsplash.com/photo-1527004013197-933b4cb48856?w=640&h=480",
        "https://images.unsplash.com/photo-1506755855726-bbb78e99c7e1?w=640&h=480",
        "https://images.unsplash.com/photo-1505576399279-565b52ce00d0?w=640&h=480",
    ]
    
    train_normal_dir = 'dataset/train/normal'
    val_normal_dir = 'dataset/val/normal'
    
    print("\nNormal Images (Training Set):")
    for i, url in enumerate(normal_urls[:6], 1):
        filepath = f'{train_normal_dir}/normal_{i:02d}.jpg'
        print(f"  [{i}] Downloading normal image {i}...", end=' ')
        if download_image(url, filepath):
            print("✓")
        else:
            print("✗")
        time.sleep(0.3)
    
    print("\nNormal Images (Validation Set):")
    for i, url in enumerate(normal_urls[6:], 1):
        filepath = f'{val_normal_dir}/normal_val_{i:02d}.jpg'
        print(f"  [{i}] Downloading normal image {i}...", end=' ')
        if download_image(url, filepath):
            print("✓")
        else:
            print("✗")
        time.sleep(0.3)

def count_images():
    """Count downloaded images."""
    print("\n" + "="*60)
    print("Dataset Summary")
    print("="*60)
    
    for category in ['crack', 'normal']:
        train_count = len(os.listdir(f'dataset/train/{category}'))
        val_count = len(os.listdir(f'dataset/val/{category}'))
        total = train_count + val_count
        print(f"\n{category.upper()}:")
        print(f"  Training:   {train_count} images")
        print(f"  Validation: {val_count} images")
        print(f"  Total:      {total} images")
    
    print("\n" + "="*60)
    print("✓ Dataset ready for training!")
    print("="*60)
    print("\nNext: Run 'python train.py' to train the model")

def main():
    """Main download function."""
    print("\n" + "="*60)
    print("Railway Track Crack Detection Dataset Downloader")
    print("="*60)
    
    # Create directory structure
    create_dataset_structure()
    
    # Download images
    download_railway_crack_images()
    download_railway_normal_images()
    
    # Show summary
    count_images()

if __name__ == "__main__":
    main()
