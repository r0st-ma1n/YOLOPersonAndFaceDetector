# YOLO Person And Face Detector

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13-green?logo=opencv)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11-orange)
![Status](https://img.shields.io/badge/status-MVP-success)

A simple computer vision project for detecting people or faces on images, videos, and webcam streams using YOLO11, OpenCV, and Python.

## Features

- Detect objects on images, video files, and webcam streams
- Filter detections by target class such as `person` or `face`
- Draw bounding boxes with confidence scores
- Show the number of detected objects on each frame
- Work with the default `yolo11n.pt` model or a custom YOLO model
- Validate input source and confidence threshold before processing

---

## Tech Stack

- Python
- Ultralytics YOLO11
- OpenCV
- NumPy

---

## CLI Arguments

### Default Run

```powershell
.venv\Scripts\python.exe main.py
```

Starts webcam detection with the default `yolo11n.pt` model and `person` class.

---

### Custom Model

```powershell
.venv\Scripts\python.exe main.py --model yolo11n.pt
```

---

### Image Detection

```powershell
.venv\Scripts\python.exe main.py --model yolo11n.pt --source input.jpg --target-class person
```

---

### Video Detection

```powershell
.venv\Scripts\python.exe main.py --model yolo11n.pt --source input.mp4 --target-class person
```

---

### Face Detection

```powershell
.venv\Scripts\python.exe main.py --model yolo11n-face.pt --source 0 --target-class face
```

Requires a YOLO model that actually contains the `face` class.

---

## Run Locally

### Clone repository

```bash
git clone https://github.com/yourname/yolo-person-face-detector.git
cd yolo-person-face-detector
```

---

### Create virtual environment

```bash
python -m venv .venv
```

Activate:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

---

### Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

### Run application

```powershell
.venv\Scripts\python.exe main.py --model yolo11n.pt --source 0 --target-class person
```

If `yolo11n.pt` is not present in the project folder, `ultralytics` downloads it automatically on first run.

---

### How to exit

Click to app window for focus and press "q" button

---

## Project Structure

```text
lab05/
├── main.py
├── requirements.txt
├── README.md
├── yolo11n.pt
└── .venv/
```

---

## Notes

- `--conf` must be in the range from `0` to `1`
- Image files are detected by extension
- Press `q` to exit video or webcam mode
- For image mode, the OpenCV window closes on any key press
- If your IDE highlights imports as errors, select the interpreter from `.venv`

---

## Future Improvements

- Save processed images and videos to disk
- Add screenshot capture when a person is detected
- Add a simple web UI with Streamlit or Gradio
- Export detection statistics
- Support configuration through `.env` or config files

---

## Author

Built as a Python computer vision pet project with YOLO11 and OpenCV.
