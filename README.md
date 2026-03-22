# Real-time Mask Detection (Python + Keras)

This small project demonstrates a real-time mask detection pipeline using transfer learning (MobileNetV2) and OpenCV for webcam capture.

Files:
- `mask_detector.py` - model builder and helper functions
- `train.py` - simple training script using ImageDataGenerator and a dataset folder
- `app.py` - real-time webcam inference (Haar cascade face detector)
- `requirements.txt` - Python dependencies
- `tests/test_model.py` - a small unit test to validate model build/predict

Quick start (Windows PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional: prepare dataset as dataset/train/with_mask and dataset/train/without_mask
python train.py --data dataset --epochs 3 --out mask_detector.h5
python app.py --model mask_detector.h5
```

Notes:
- The project uses MobileNetV2 pretrained on ImageNet for transfer learning. Training on a small dataset may require unfreezing some layers and using a lower learning rate.
- For improved face detection use a DNN face detector (OpenCV) or an MTCNN implementation.
