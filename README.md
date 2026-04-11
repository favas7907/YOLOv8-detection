# YOLOv8 Object Detection

A minimal, self-contained Python project that runs [YOLOv8](https://docs.ultralytics.com/) object detection on a single image and saves the annotated result.

## 📁 Project Structure

```
.
├── detect.py          # Main detection script
├── requirements.txt   # Python dependencies
├── results.jpg        # Output – annotated image (generated after running)
└── README.md
```

## ⚡ Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/favas7907/YOLOv8-detection.git
cd <your-repo>

# 2. Create & activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run detection
python detect.py
```

The first run downloads the ~6 MB `yolov8n.pt` weights automatically.  
The annotated image is saved as **`results.jpg`** in the project root.

## 🔍 How It Works

| Step | Code | Description |
|------|------|-------------|
| 1 | `YOLO("yolov8n.pt")` | Loads the nano pre-trained model |
| 2 | `model.predict(source=...)` | Runs inference with conf ≥ 0.25 |
| 3 | `save=True` | Ultralytics saves annotated image |
| 4 | `shutil.copy(...)` | Script copies result to `results.jpg` |

## 🎛️ Configuration

Edit these variables in `detect.py`:

```python
IMAGE_URL = "https://ultralytics.com/images/bus.jpg"  # any URL or local path
model     = YOLO("yolov8n.pt")    # n / s / m / l / x for size vs. accuracy
conf      = 0.25                  # confidence threshold (0–1)
iou       = 0.45                  # NMS IoU threshold (0–1)
```

## 📸 Sample Output

(https://github.com/user-attachments/assets/0b5396e1-a494-485b-9bf9-39ebebe19ca0)


Detected objects in the sample bus image: **person × 4, bus × 1, stop sign × 1**

## 📚 Resources

- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/)
- [YOLOv8 Complete Tutorial](https://youtu.be/wuZtUMEiKWY)
- [YOLOv8 Real-Time Detection](https://youtu.be/QV85eYOb7gk)
