import cv2
from ultralytics import YOLO
import easyocr
import re
import uuid
import os
import numpy as np

# Load models
model = YOLO("model/indian-plates.pt")
reader = easyocr.Reader(['en'])

os.makedirs("static/results", exist_ok=True)

# ----------------------------------------
# Preprocessing (STRONG + CLEAN OCR)
# ----------------------------------------
def preprocess_plate(plate):
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)

    # Resize (VERY IMPORTANT)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # Increase contrast
    gray = cv2.equalizeHist(gray)

    # Sharpen
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, kernel)

    # Binary threshold
    _, thresh = cv2.threshold(sharp, 120, 255, cv2.THRESH_BINARY)

    return thresh

# ----------------------------------------
# Clean OCR text (Indian format)
# ----------------------------------------
def clean_text(text):
    text = text.upper()
    text = re.sub(r'[^A-Z0-9]', '', text)

    if len(text) < 6:
        return text

    letter_fix = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z", "6": "G"}
    digit_fix  = {"O": "0", "I": "1", "B": "8", "S": "5", "Q": "0", "Z": "2", "G": "6"}

    result = list(text)
    for i, ch in enumerate(result):
        if i < 2:
            result[i] = letter_fix.get(ch, ch)
        elif i < 4:
            result[i] = digit_fix.get(ch, ch)
        elif i < 6:
            result[i] = letter_fix.get(ch, ch)
        else:
            result[i] = digit_fix.get(ch, ch)

    return "".join(result)

# ----------------------------------------
# OCR
# ----------------------------------------
def run_ocr(plate_crop):
    # Resize (important)
    plate_crop = cv2.resize(plate_crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    results = reader.readtext(plate_crop)

    best_text = ""
    best_conf = 0.0

    for (bbox, text, conf) in results:
        print("RAW OCR:", text, conf)

        cleaned = clean_text(text)

        if len(cleaned) >= 6 and conf > best_conf:
            best_text = cleaned
            best_conf = conf

    return best_text, round(best_conf * 100, 1)

# ----------------------------------------
# MAIN DETECTION FUNCTION
# ----------------------------------------
def detect_plate(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return None, None, None

    # Resize for better detection
    img = cv2.resize(img, (640, 640))

    # Lower confidence threshold
    results = model(img, conf=0.2)[0]

    best_plate = ""
    best_conf = 0.0
    found = False

    if results.boxes is None or len(results.boxes) == 0:
        print("No detections from YOLO")

    for box in results.boxes.data.tolist():
        x1, y1, x2, y2, yolo_score, class_id = box

        print("YOLO score:", yolo_score)

        if yolo_score < 0.2:
            continue

        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        plate_crop = img[y1:y2, x1:x2]
        if plate_crop.size == 0:
            continue

        plate_text, ocr_conf = run_ocr(plate_crop)

        if not plate_text:
            plate_text = "Unreadable"

        if ocr_conf > best_conf:
            best_plate = plate_text
            best_conf = ocr_conf

        found = True

        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 80), 3)

        label = f"{plate_text}  {ocr_conf}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(img, (x1, y1 - th - 14), (x1 + tw + 8, y1), (0, 255, 80), -1)
        cv2.putText(img, label, (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    if not found:
        return None, None, None

    result_filename = f"results/result_{uuid.uuid4().hex[:8]}.jpg"
    result_path = f"static/{result_filename}"
    cv2.imwrite(result_path, img)

    return best_plate, best_conf, result_path