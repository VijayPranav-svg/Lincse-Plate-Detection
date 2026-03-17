# Automatic License Plate Detection and Recognition System
### B.Tech Digital Image Processing Project

---

## Project Description

This project implements a **real-time License Plate Detection and Recognition (LPR)** system as a Flask web application. Users upload a vehicle image via the browser, and the backend processes it using classical **Digital Image Processing (DIP)** techniques to locate and read the license plate.

---

## Features

- Upload any vehicle image (JPG / PNG / BMP / WEBP)
- Automatic plate detection using OpenCV DIP pipeline
- OCR-based plate number extraction using Tesseract
- Clean dark-themed web interface
- Displays: original image, bounding-box image, cropped plate, extracted text
- Drag-and-drop image upload with live preview
- Error handling when no plate is detected

---

## Technology Stack

| Layer      | Technology            |
|------------|-----------------------|
| Backend    | Python 3, Flask       |
| DIP Engine | OpenCV, NumPy         |
| OCR        | Tesseract + pytesseract |
| Frontend   | HTML5, CSS3, Vanilla JS |

---

## Project Structure

```
license_plate_web_app/
├── app.py                  # Flask server & routes
├── plate_detection.py      # Core DIP algorithm
├── ocr.py                  # OCR text extraction
├── utils.py                # Helper functions
├── templates/
│   └── index.html          # Web interface
├── static/
│   ├── styles.css          # Styling
│   ├── uploads/            # Uploaded images (auto-created)
│   └── results/            # Processed images (auto-created)
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Clone / Download the project

```bash
cd license_plate_web_app
```

### 2. (Recommended) Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Tesseract OCR engine

**Windows:**
- Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
- Install and note the path (usually `C:\Program Files\Tesseract-OCR\tesseract.exe`)
- If Tesseract is not on your PATH, add this line to `ocr.py`:
  ```python
  pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
  ```

**Ubuntu / Debian:**
```bash
sudo apt-get install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

---

## How to Run

```bash
python app.py
```

Then open your browser at:

```
http://127.0.0.1:5000
```

---

## Image Processing Pipeline

The detection follows a standard DIP pipeline:

```
Input Image
    │
    ▼
1. Resize         → Normalise to 800px width for consistent processing
    │
    ▼
2. Grayscale      → Convert BGR → single-channel intensity image
    │
    ▼
3. Gaussian Blur  → 5×5 kernel convolution to suppress noise
    │
    ▼
4. Canny Edges    → Multi-stage edge detector (low=30, high=200)
    │
    ▼
5. Morphological  → Dilation + Erosion (Closing) to fill plate border gaps
    │
    ▼
6. Contour Find   → Trace boundaries of all closed white regions
    │
    ▼
7. Shape Filter   → Keep contours with 4 vertices & aspect ratio 2:1–6:1
    │
    ▼
8. ROI Extract    → Crop the plate region from the original image
    │
    ▼
9. Otsu Threshold → Binarise plate crop for OCR
    │
    ▼
10. Tesseract OCR → Extract alphanumeric plate text (PSM 7, OEM 3)
    │
    ▼
Output: Plate Number String
```

---

## Tips for Best Results

- Use clear, straight-on photos of the vehicle
- Plate should be visible and unobstructed
- Good lighting improves OCR accuracy
- If OCR fails, try an image taken from closer / at a lower angle

---

## Concepts Covered (Viva Reference)

| Concept                        | Where Used              |
|-------------------------------|-------------------------|
| Grayscale conversion           | plate_detection.py, ocr.py |
| Spatial filtering (Gaussian)   | plate_detection.py, ocr.py |
| Edge detection (Canny)         | plate_detection.py      |
| Morphological operations       | plate_detection.py, ocr.py |
| Contour detection              | plate_detection.py      |
| Aspect ratio analysis          | plate_detection.py      |
| Region of Interest (ROI)       | plate_detection.py      |
| Image thresholding (Otsu)      | ocr.py                  |
| Adaptive thresholding          | ocr.py                  |
| OCR (Tesseract)                | ocr.py                  |

---

*B.Tech – Digital Image Processing Course Project*
