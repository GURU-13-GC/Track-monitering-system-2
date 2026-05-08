"""
Synthetic railway track image generator for training.
Creates synthetic crack and normal railway track images.
"""

import numpy as np
from PIL import Image, ImageDraw
import random
import os

def create_crack_image(width=224, height=224):
    """Generate a synthetic railway track with cracks."""
    
    # Create base image (dark gray/black)
    img = Image.new('RGB', (width, height), color=(40, 40, 40))
    draw = ImageDraw.Draw(img, 'RGBA')
    
    # Draw railway tracks (two parallel lines)
    track_y_1 = height // 3
    track_y_2 = 2 * height // 3
    
    # Left rail
    draw.line([(0, track_y_1), (width, track_y_1)], fill=(100, 100, 100), width=3)
    # Right rail
    draw.line([(0, track_y_2), (width, track_y_2)], fill=(100, 100, 100), width=3)
    
    # Draw sleepers (wood ties)
    for x in range(0, width, 30):
        draw.rectangle([x, track_y_1 - 8, x + 20, track_y_2 + 8], fill=(80, 60, 40), outline=(60, 45, 30))
    
    # Draw MULTIPLE CRACKS randomly
    num_cracks = random.randint(3, 8)
    for _ in range(num_cracks):
        # Random crack starting position
        start_x = random.randint(0, width - 1)
        start_y = random.randint(int(track_y_1 + 10), int(track_y_2 - 10))
        
        # Create a zig-zag crack pattern
        current_x, current_y = start_x, start_y
        crack_length = random.randint(40, 100)
        
        for step in range(crack_length):
            next_x = current_x + random.randint(-2, 3)
            next_y = current_y + random.randint(-1, 2)
            
            # Keep crack within image bounds
            next_x = max(0, min(width - 1, next_x))
            next_y = max(0, min(height - 1, next_y))
            
            # Draw crack line
            draw.line([(current_x, current_y), (next_x, next_y)], fill=(0, 0, 0), width=2)
            # Add shadow for depth
            draw.line([(current_x + 1, current_y + 1), (next_x + 1, next_y + 1)], fill=(50, 50, 50), width=1)
            
            current_x, current_y = next_x, next_y
    
    # Add noise and grittiness
    pixels = np.array(img)
    noise = np.random.randint(-10, 10, pixels.shape)
    pixels = np.clip(pixels.astype(int) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(pixels)
    
    return img

def create_normal_image(width=224, height=224):
    """Generate a synthetic normal railway track without cracks."""
    
    # Create base image (dark gray/black)
    img = Image.new('RGB', (width, height), color=(50, 50, 50))
    draw = ImageDraw.Draw(img, 'RGBA')
    
    # Draw railway tracks (two parallel lines)
    track_y_1 = height // 3
    track_y_2 = 2 * height // 3
    
    # Left rail with shine
    draw.line([(0, track_y_1), (width, track_y_1)], fill=(120, 120, 120), width=4)
    draw.line([(0, track_y_1 - 15), (width, track_y_1 - 15)], fill=(90, 90, 90), width=1)
    
    # Right rail
    draw.line([(0, track_y_2), (width, track_y_2)], fill=(120, 120, 120), width=4)
    draw.line([(0, track_y_2 - 15), (width, track_y_2 - 15)], fill=(90, 90, 90), width=1)
    
    # Draw sleepers (wood ties) - healthy looking
    for x in range(0, width, 30):
        # Main sleeper
        draw.rectangle([x, track_y_1 - 10, x + 22, track_y_2 + 10], fill=(100, 80, 50), outline=(80, 65, 40))
        # Add horizontal lines to make it look more realistic
        draw.line([(x, track_y_1 + 5), (x + 22, track_y_1 + 5)], fill=(80, 65, 40), width=1)
    
    # Add slight variations but NO cracks
    for _ in range(5):
        # Add small dirt spots
        spot_x = random.randint(0, width - 20)
        spot_y = random.randint(int(track_y_1 + 20), int(track_y_2 - 20))
        draw.ellipse([spot_x, spot_y, spot_x + 15, spot_y + 15], fill=(60, 55, 50))
    
    # Add subtle noise
    pixels = np.array(img)
    noise = np.random.randint(-5, 5, pixels.shape)
    pixels = np.clip(pixels.astype(int) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(pixels)
    
    return img

def generate_dataset(num_per_class=50):
    """Generate synthetic dataset."""
    
    print("\n" + "="*60)
    print("Generating Synthetic Railway Track Dataset")
    print("="*60)
    
    # Create directories
    os.makedirs('dataset/train/crack', exist_ok=True)
    os.makedirs('dataset/train/normal', exist_ok=True)
    os.makedirs('dataset/val/crack', exist_ok=True)
    os.makedirs('dataset/val/normal', exist_ok=True)
    
    print("\nGenerating Crack Images...")
    # Generate training crack images
    for i in range(int(num_per_class * 0.8)):
        img = create_crack_image()
        img.save(f'dataset/train/crack/synthetic_crack_{i:03d}.jpg', 'JPEG', quality=90)
        if (i + 1) % 10 == 0:
            print(f"  ✓ Generated {i + 1} training crack images")
    
    # Generate validation crack images
    for i in range(int(num_per_class * 0.2)):
        img = create_crack_image()
        img.save(f'dataset/val/crack/synthetic_crack_val_{i:03d}.jpg', 'JPEG', quality=90)
    print(f"  ✓ Generated {int(num_per_class * 0.2)} validation crack images")
    
    print("\nGenerating Normal Images...")
    # Generate training normal images
    for i in range(int(num_per_class * 0.8)):
        img = create_normal_image()
        img.save(f'dataset/train/normal/synthetic_normal_{i:03d}.jpg', 'JPEG', quality=90)
        if (i + 1) % 10 == 0:
            print(f"  ✓ Generated {i + 1} training normal images")
    
    # Generate validation normal images
    for i in range(int(num_per_class * 0.2)):
        img = create_normal_image()
        img.save(f'dataset/val/normal/synthetic_normal_val_{i:03d}.jpg', 'JPEG', quality=90)
    print(f"  ✓ Generated {int(num_per_class * 0.2)} validation normal images")
    
    # Print summary
    print("\n" + "="*60)
    print("Dataset Generation Complete!")
    print("="*60)
    
    for category in ['crack', 'normal']:
        train_count = len(os.listdir(f'dataset/train/{category}'))
        val_count = len(os.listdir(f'dataset/val/{category}'))
        total = train_count + val_count
        print(f"\n{category.upper()}:")
        print(f"  Training:   {train_count} images")
        print(f"  Validation: {val_count} images")
        print(f"  Total:      {total} images")
    
    print("\n✓ Ready for training! Run: python train.py")

if __name__ == "__main__":
    generate_dataset(num_per_class=50)
