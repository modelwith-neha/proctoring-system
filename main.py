import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
from ultralytics import RTDETR

import os
import time
import signal
import sys
from datetime import datetime

# Global flag for graceful shutdown
running = True

def signal_handler(sig, frame):
    global running
    print("\n\n🛑 Ctrl+C pressed - Gracefully stopping exam monitoring...")
    running = False

# Set up signal handler for Ctrl+C
signal.signal(signal.SIGINT, signal_handler)

# Create models directory if it doesn't exist
models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
os.makedirs(models_dir, exist_ok=True)

# Model file paths
rtdetr_model_path = os.path.join(models_dir, 'rtdetr-l.pt')
yolo_model_path = os.path.join(models_dir, 'yolov8n.pt')

# Function to download models if they don't exist
def download_models():
    import urllib.request
    
    # Download YOLOv8n if it doesn't exist
    if not os.path.exists(yolo_model_path):
        print("⬇️  Downloading YOLOv8n model...")
        try:
            url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
            urllib.request.urlretrieve(url, yolo_model_path)
            print("✅ YOLOv8n model downloaded successfully!")
        except Exception as e:
            print(f"❌ Failed to download YOLOv8n model: {e}")
    
    # Note: RT-DETR will be auto-downloaded by ultralytics when first accessed
    print(f"📁 Models directory: {models_dir}")

# Download models if needed
download_models()

# Initialize MediaPipe and RT-DETR
mp_face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
mp_face_detection = mp.solutions.face_detection.FaceDetection()

# Load RT-DETR model (correct model name)
print("🔄 Loading RT-DETR model...")
try:
    rtdetr_model = RTDETR(rtdetr_model_path)  # Use model from models directory
    print("✅ RT-DETR model loaded successfully!")
except Exception as e:
    print(f"⚠️ RT-DETR failed to load: {e}")
    print("🔄 Falling back to YOLO...")
    rtdetr_model = YOLO(yolo_model_path)  # Use model from models directory
    print("✅ YOLO model loaded as fallback!")

model = rtdetr_model

# Object categories for exam proctoring
ALLOWED_OBJECTS = {
    # Writing instruments (allowed)
    'pen': {'color': (0, 255, 0), 'alert': False, 'name': 'Pen'},
    'pencil': {'color': (0, 255, 0), 'alert': False, 'name': 'Pencil'},
    
    # Basic items (allowed)
    'bottle': {'color': (0, 255, 0), 'alert': False, 'name': 'Water Bottle'},
    'cup': {'color': (0, 255, 0), 'alert': False, 'name': 'Cup'},
    'scissors': {'color': (0, 255, 0), 'alert': False, 'name': 'Scissors'},
}

CHEATING_OBJECTS = {
    # Electronic devices (not allowed)
    'cell phone': {'color': (0, 0, 255), 'alert': True, 'name': 'Cell Phone'},
    'laptop': {'color': (0, 0, 255), 'alert': True, 'name': 'Laptop'},
    'tv': {'color': (0, 0, 255), 'alert': True, 'name': 'TV/Monitor'},
    'remote': {'color': (0, 0, 255), 'alert': True, 'name': 'Remote'},
    'mouse': {'color': (0, 0, 255), 'alert': True, 'name': 'Mouse'},
    'keyboard': {'color': (0, 0, 255), 'alert': True, 'name': 'Keyboard'},
    
    # Paper materials (not allowed)
    'book': {'color': (0, 0, 255), 'alert': True, 'name': 'Book'},
    'newspaper': {'color': (0, 0, 255), 'alert': True, 'name': 'Newspaper'},
}

# Combine all objects for easy lookup
ALL_OBJECTS = {**ALLOWED_OBJECTS, **CHEATING_OBJECTS}

print("📋 Object Categories Loaded:")
print(f"✅ Allowed items: {list(ALLOWED_OBJECTS.keys())}")
print(f"❌ Prohibited items: {list(CHEATING_OBJECTS.keys())}")

# Enhanced tracking variables
away_count = 0
phone_detected_count = 0
unauthorized_person_detected_count = 0
total_frames = 0

# Calibration values
calibrated_pitch = 0
calibrated_yaw = 0

# Thresholds (increased by 20%)
MAX_YAW_OFFSET = 110 * 1.35  # Increased by 35%
MAX_PITCH_OFFSET = 140 * 1.35  # Increased by 35%

# 3D Model points for head pose estimation
model_points = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)

# Estimate head pose
def estimate_head_pose(landmarks, width, height):
    image_points = np.array([
        (landmarks[1].x * width, landmarks[1].y * height),
        (landmarks[152].x * width, landmarks[152].y * height),
        (landmarks[33].x * width, landmarks[33].y * height),
        (landmarks[263].x * width, landmarks[263].y * height),
        (landmarks[61].x * width, landmarks[61].y * height),
        (landmarks[291].x * width, landmarks[291].y * height)
    ], dtype=np.float64)

    focal_length = width
    camera_matrix = np.array([
        [focal_length, 0, width / 2],
        [0, focal_length, height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    success, rotation_vector, _ = cv2.solvePnP(model_points, image_points, camera_matrix, np.zeros((4, 1)))
    if not success:
        return None

    rmat, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    return angles  # pitch, yaw, roll

# Check if user is looking away
def is_looking_away(pitch, yaw):
    pitch_offset = abs(pitch - calibrated_pitch)
    yaw_offset = abs(yaw - calibrated_yaw)
    return pitch_offset > MAX_PITCH_OFFSET or yaw_offset > MAX_YAW_OFFSET

# Detect multiple faces
def detect_multiple_faces(detections):
    return len(detections) > 1

# Start capturing
cap = cv2.VideoCapture(0)

#Change to video file for testing   
#cap = cv2.VideoCapture("test_video2.mp4")

total_frames = 0
lookaway_frames = 0
multi_face_frames = 0

# === PRE-CALIBRATION TIMER AND MESSAGE ===
for i in range(5, 0, -1):
    ret, frame = cap.read()
    if not ret:
        break
    cv2.putText(frame, "Please face the camera directly for calibration.", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Calibration starts in: {i}", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("Proctoring System", frame)
    cv2.waitKey(1000)

# === CALIBRATION PHASE ===

def perform_calibration(duration=3, window_name="Proctoring System"):
    """Collect head-pose samples for `duration` seconds. Returns (pitch_mean, yaw_mean) or None."""
    samples = []
    start_time = time.time()
    while time.time() - start_time < duration and running:
        ret, frame = cap.read()
        if not ret:
            break

        height, width, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_mesh_results = mp_face_mesh.process(rgb_frame)
        if face_mesh_results.multi_face_landmarks:
            landmarks = face_mesh_results.multi_face_landmarks[0].landmark
            angles = estimate_head_pose(landmarks, width, height)
            if angles:
                pitch, yaw, _ = angles
                samples.append((pitch, yaw))

        seconds_left = max(0, duration - int(time.time() - start_time))
        cv2.putText(frame, "Calibrating... Keep your face straight!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Seconds left: {seconds_left}", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            return None

    if samples:
        pitch_mean = float(np.mean([s[0] for s in samples]))
        yaw_mean = float(np.mean([s[1] for s in samples]))
        return (pitch_mean, yaw_mean)
    return None

# Try initial calibration
calib = perform_calibration(duration=3)

# If initial calibration failed (no face/pose), warn the user and allow a retry
if calib is None:
    warn_duration = 8  # seconds to wait for user to fix position
    warn_start = time.time()
    print("⚠️ No valid face/pose detected during calibration. Please position your face in front of the camera.")

    while time.time() - warn_start < warn_duration and running:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, "No face detected. Please position yourself for calibration.", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        seconds_left = int(warn_duration - (time.time() - warn_start))
        cv2.putText(frame, f"Retrying calibration in: {seconds_left}s", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imshow("Proctoring System", frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break

        # Quickly check if face appears during the warning period
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_mesh_results = mp_face_mesh.process(rgb_frame)
        if face_mesh_results.multi_face_landmarks:
            # Attempt calibration again immediately
            calib = perform_calibration(duration=3)
            break

    # After warning/retry period, if still no calibration, fail
    if calib is None:
        error_msg = "❌ Calibration failed: no valid face/pose detected. Test will not start."
        print(error_msg)

        # Display the error message on-screen so the user can see it and decide to fix position or quit
        display_start = time.time()
        display_duration = 8  # seconds to show the error message
        while time.time() - display_start < display_duration and running:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            # Draw a semi-transparent red box for visibility
            overlay = frame.copy()
            box_top = int(h * 0.3)
            box_bottom = int(h * 0.7)
            cv2.rectangle(overlay, (0, box_top), (w, box_bottom), (0, 0, 255), -1)
            alpha = 0.6
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

            # Show messages centered within the box
            text_y = int(h * 0.5)
            cv2.putText(frame, error_msg, (50, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, "Please position your face and restart the test.", (50, text_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            cv2.putText(frame, "Press 'q' or ESC to quit.", (50, text_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow("Proctoring System", frame)
            key = cv2.waitKey(100) & 0xFF
            if key in (ord('q'), 27):
                break

        cap.release()
        cv2.destroyAllWindows()
        sys.exit(1)

# Successful calibration
calibrated_pitch, calibrated_yaw = calib
print(f"✅ Calibration complete. Pitch={calibrated_pitch:.2f}, Yaw={calibrated_yaw:.2f}")

# === MAIN MONITORING LOOP ===
start_session_time = time.time()

print("🚀 Starting exam monitoring...")
print("📋 Controls:")
print("   - Press 'q' to quit gracefully")
print("   - Press 's' to save screenshot")
print("   - Press ESC for emergency stop")
print("   - Press Ctrl+C to force stop")
print("   - Click the X button on video window to close")

while cap.isOpened() and running:
    ret, frame = cap.read()
    if not ret:
        break

    total_frames += 1
    height, width, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_mesh_results = mp_face_mesh.process(rgb_frame)
    face_detection_results = mp_face_detection.process(rgb_frame)

    phone_detected = False
    cheating_detected = False

    if face_mesh_results.multi_face_landmarks:
        landmarks = face_mesh_results.multi_face_landmarks[0].landmark
        angles = estimate_head_pose(landmarks, width, height)

        if angles:
            pitch, yaw, roll = angles

            if is_looking_away(pitch, yaw):
                away_count += 1
                lookaway_frames += 1
                cv2.putText(frame, "LOOKING AWAY!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.putText(frame, f"Pitch: {pitch:.1f}", (width - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Yaw: {yaw:.1f}", (width - 200, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if face_detection_results.detections and detect_multiple_faces(face_detection_results.detections):
        unauthorized_person_detected_count += 1
        multi_face_frames += 1
        cv2.putText(frame, "MULTIPLE PEOPLE DETECTED!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Enhanced object detection with categorization
    detected_objects = []
    cheating_detected = False
    
    results = model(frame, stream=True, verbose=False)
    for result in results:
        for box in result.boxes:
            cls = result.names[int(box.cls[0])]
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Check if object is in our monitoring categories
            if cls in ALL_OBJECTS:
                obj_info = ALL_OBJECTS[cls]
                
                # Get color and properties
                color = obj_info['color']
                is_cheating = obj_info['alert']
                display_name = obj_info['name']
                
                # Draw bounding box with appropriate color and thickness
                thickness = 3 if is_cheating else 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                
                # Create label with confidence
                label = f"{display_name} ({confidence:.2f})"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                
                # Draw label background
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                             (x1 + label_size[0], y1), color, -1)
                
                # Draw label text
                cv2.putText(frame, label, (x1, y1 - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Track detections
                detected_objects.append({
                    'name': display_name,
                    'class': cls,
                    'confidence': confidence,
                    'is_cheating': is_cheating
                })
                
                if is_cheating:
                    cheating_detected = True
                    if cls == "cell phone":
                        # Count detections of the specific 'cell phone' class directly
                        phone_detected_count += 1

    # Display cheating alerts
    if cheating_detected:
        cv2.putText(frame, "🚨 PROHIBITED OBJECTS DETECTED!", (50, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    
    # Display object summary on frame
    if detected_objects:
        y_pos = 200
        for obj in detected_objects[:3]:  # Show max 3 objects
            status = "❌" if obj['is_cheating'] else "✅"
            text = f"{status} {obj['name']}"
            color = (0, 0, 255) if obj['is_cheating'] else (0, 255, 0)
            cv2.putText(frame, text, (50, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            y_pos += 30

    # Display instructions on frame
    cv2.putText(frame, "Press 'q' to quit, 's' to save screenshot", (10, height - 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    cv2.imshow("Proctoring System", frame)
    
    # Handle keyboard input for graceful exit
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("\n🛑 Gracefully stopping exam monitoring...")
        break
    elif key == ord('s'):  # Save screenshot
        from datetime import datetime
        screenshot_name = f"exam_screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(screenshot_name, frame)
        print(f"📸 Screenshot saved: {screenshot_name}")
    elif key == 27:  # ESC key
        print("\n🛑 Emergency stop (ESC pressed)...")
        break
    
    # Check if window was closed
    if cv2.getWindowProperty("Proctoring System", cv2.WND_PROP_VISIBLE) < 1:
        print("\n🛑 Window closed - stopping monitoring...")
        break

    total_frames += 1
    
cap.release()
if total_frames > 0:
    lookaway_pct = 100 * lookaway_frames / total_frames
    phone_pct = 100 * phone_detected_count / total_frames
    multi_face_pct = 100 * multi_face_frames / total_frames

    print("=== ENHANCED EXAM MONITORING SUMMARY ===")
    print(f"Total frames: {total_frames}")
    print(f"Lookaway: {lookaway_frames} frames ({lookaway_pct:.2f}%)")
    print(f"Phone detected: {phone_detected_count} frames ({phone_pct:.2f}%)")
    print(f"Multiple faces: {multi_face_frames} frames ({multi_face_pct:.2f}%)")
    print("\n📋 Monitored Object Categories:")
    print(f"✅ Allowed objects: {', '.join(ALLOWED_OBJECTS.keys())}")
    print(f"❌ Prohibited objects: {', '.join(CHEATING_OBJECTS.keys())}")
else:
    print("No frames processed from the video.")

cv2.destroyAllWindows()

# === SESSION SUMMARY ===
duration = int(time.time() - start_session_time)
print(f"\n=== SESSION SUMMARY ===")
print(f"Total Duration: {duration} seconds")
print(f"Looking Away: {away_count / total_frames * 100:.2f}%")
print(f"Phone Detection: {phone_detected_count / total_frames * 100:.2f}%")
print(f"Unauthorized Person Detection: {unauthorized_person_detected_count / total_frames * 100:.2f}%")
