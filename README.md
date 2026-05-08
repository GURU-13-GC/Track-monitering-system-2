# Railway Track Crack Detection System

A computer vision system using YOLOv8 Classification to detect cracks in railway tracks.

## Project Structure

```
Railway/
├── requirements.txt          # Python dependencies
├── train.py                  # Training script
├── predict.py                # Inference and webcam prediction
├── dataset/                  # Dataset folder
│   ├── train/
│   │   ├── crack/           # Crack images for training
│   │   └── normal/          # Normal (no crack) images
│   └── val/
│       ├── crack/           # Crack images for validation
│       └── normal/          # Normal images for validation
└── runs/                     # Generated after training
    └── classify/
        └── train/
            └── weights/
                ├── best.pt   # Best model (used for prediction)
                └── last.pt   # Last checkpoint
```

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset
Create the following directory structure and organize your images:
```
dataset/
├── train/
│   ├── crack/       # Place crack images here
│   └── normal/      # Place normal images here
└── val/
    ├── crack/       # Place validation crack images
    └── normal/      # Place validation normal images
```

**Dataset Requirements:**
- Minimum 50-100 images per class for best results
- Images can be JPG, PNG, or other common formats
- Recommended image size: 224x224 (will be resized during training)

### 3. Train the Model
```bash
python train.py
```

**Training Details:**
- Model: YOLOv8n-cls (Nano classification)
- Epochs: 50
- Image Size: 224x224
- Output: Trained model saved to `runs/classify/train/weights/best.pt`

### 4. Run Predictions

#### Option A: Predict on Single Image
Edit `predict.py` and uncomment the image prediction line:
```python
detector.predict_image('path/to/test/image.jpg', show=True)
```

Then run:
```bash
python predict.py
```

#### Option B: Real-time Webcam Prediction
Simply run:
```bash
python predict.py
```

Press 'q' to quit the webcam stream.

## Features

✅ **Image Prediction**: Single image crack detection
✅ **Webcam Prediction**: Real-time video stream crack detection
✅ **Confidence Threshold**: Default 0.8 (adjustable, range: 0-1)
✅ **Visual Overlay**: 
   - Red background: "CRACK DETECTED"
   - Green background: "NO CRACK"
✅ **Detailed Output**: Class name, confidence scores, and predictions
✅ **Beginner-Friendly Code**: Well-commented and easy to understand

## Model Performance Metrics

After training, you can find:
- Training curves in: `runs/classify/train/results.csv`
- Training images in: `runs/classify/train/`
- Model weights in: `runs/classify/train/weights/`

## Customization

### Change Confidence Threshold
```python
detector = CrackDetector(
    model_path='runs/classify/train/weights/best.pt',
    confidence_threshold=0.7  # Change from 0.8 to 0.7
)
```

### Use Different Model Size
In `train.py`, change the model:
```python
# Options: yolov8n-cls, yolov8s-cls, yolov8m-cls, yolov8l-cls, yolov8x-cls
model = YOLO('yolov8s-cls.pt')  # Small model (more accurate but slower)
```

### Change Training Parameters
Edit `train.py`:
```python
results = model.train(
    epochs=100,        # More epochs for better accuracy
    imgsz=224,         # Image size
    device=0,          # GPU device (0 for first GPU, -1 for CPU)
    patience=10,       # Early stopping
)
```

## Troubleshooting

### Model Not Found
```
FileNotFoundError: Model not found at: runs/classify/train/weights/best.pt
```
**Solution**: Ensure you've trained the model first with `python train.py`

### Webcam Not Opening
**Solution**: 
- Check if your webcam is connected
- Verify no other application is using the webcam
- Try changing `device=0` to another number

### Out of Memory
**Solution**:
- Reduce image size in `train.py`: `imgsz=192`
- Use smaller model: `yolov8n-cls.pt` (Nano)
- Reduce batch size if applicable

## Performance Tips

1. **More Training Data**: 200+ images per class for better results
2. **Data Augmentation**: YOLOv8 applies augmentation automatically
3. **Balanced Dataset**: Similar number of crack and normal images
4. **High-Quality Images**: Clear, well-lit railway track images

## System Requirements

- **Python**: 3.8 or higher
- **GPU**: NVIDIA GPU recommended (CPU works but slower)
- **RAM**: 4GB minimum
- **Disk Space**: 2GB for model and dependencies

## License

This project uses YOLOv8 which is released under the AGPL-3.0 license.

## References

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [OpenCV Documentation](https://docs.opencv.org/)
