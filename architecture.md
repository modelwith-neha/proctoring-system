# Exam Cheating Detection System Architecture

## Overview
This system is a real-time exam proctoring application that uses computer vision and deep learning to monitor a candidate during an exam. It detects suspicious objects, analyzes facial behavior, and provides session analytics.

## Components

### 1. Video Capture
- **Technology:** OpenCV
- **Function:** Captures live webcam feed for analysis.

### 2. Object Detection
- **Technology:** RT-DETR (primary), YOLO (fallback)
- **Function:** Detects objects in the video frame (e.g., cell phone, book, bottle).
- **Model Files:** `rtdetr-l.pt` (RT-DETR), `yolov8n.pt` (YOLO)

### 3. Face & Behavior Analysis
- **Technology:** MediaPipe (Face Mesh, Face Detection)
- **Function:**
  - Detects faces and facial landmarks
  - Analyzes mouth opening (reading out)
  - Tracks eye gaze direction (peeping)
  - Estimates head pose (looking away)
  - Detects multiple faces/eyes

### 4. Calibration
- **Function:** Calibrates head pose at session start to establish baseline for 'looking away' detection.

### 5. Suspicious Activity Tracking
- **Function:** Maintains statistics for suspicious and safe objects, mouth open, peeping, and multiple faces.
- **Logic:** Issues warnings and penalizes session if repeated suspicious activity is detected.

### 6. Visual Overlays & UI
- **Technology:** OpenCV
- **Function:**
  - Draws bounding boxes, overlays, and warning banners
  - Displays session status and instructions

### 7. Session Summary & Analytics
- **Function:** At session end, prints detailed statistics (duration, frames, suspicious/safe activity, warnings, penalties).

### 8. Control Flow & Error Handling
- **Function:**
  - Handles webcam and calibration errors gracefully
  - Allows user to quit or save screenshots
  - Closes feed automatically on penalized session

## Data Flow
1. **Webcam Frame → Object Detection → Suspicious/Safe Object Stats**
2. **Webcam Frame → Face Mesh/Detection → Behavior Analysis (mouth, eyes, head pose, multiple faces)**
3. **Behavior & Object Stats → Warning Logic → UI Overlays**
4. **Session End → Summary & Analytics Output**

## Technologies Used
- Python
- OpenCV
- MediaPipe
- Ultralytics RT-DETR & YOLO
- Numpy

## Directory Structure
- `main.py` / `proctoring_system_local.py`: Main script
- `models/`: Model files
- `scripts/`: Utility scripts
- `requirements.txt`: Dependencies

## Extensibility
- Easily add new suspicious/safe objects via label mapping
- Modular detection and analytics logic
- Visual UI can be customized for demo purposes

---
For a detailed flow chart, see the separate diagram file.
