# 🚗 Indian Number Plate Detector

An AI-powered number plate detection system built with YOLOv8 and EasyOCR, 
designed specifically for Indian number plates.

## Features
- Number plate detection using fine-tuned YOLOv8
- OCR text extraction using EasyOCR
- Indian plate format auto-correction (XX 00 XX 0000)
- Detection history with SQLite
- Modern dark UI with Flask + Bootstrap 5
- Copy to clipboard, download result image

## Tech Stack
- Python, Flask
- YOLOv8 (Ultralytics)
- EasyOCR
- OpenCV
- SQLite
- Bootstrap 5

## How to Run

### 1. Clone the repo
git clone https://github.com/this-is-abijith/indian-plate-detector.git
cd indian-plate-detector

### 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

### 3. Install dependencies
pip install -r requirements.txt

### 4. Download and train the model
Add your Roboflow API key to download_model.py, then:
python download_model.py

Train YOLOv8 on the downloaded dataset:
yolo task=detect mode=train model=yolov8n.pt data="License-Plate-Recognition-4/data.yaml" epochs=30 imgsz=640 name=plate-detector

Copy trained weights:
copy runs\detect\plate-detector\weights\best.pt model\indian-plates.pt

### 5. Run the app
python app.py

Open http://127.0.0.1:5000

## Improvements over v1
- Fine-tuned YOLOv8 instead of generic model
- Dual OCR pipeline (raw + preprocessed crop)
- Indian plate format-aware character correction
- Detection history with timestamps
- Better UI with confidence score display

## Previous Version
https://github.com/this-is-abijith/ai-number-plate-detector