"""
Laptop-Webcam Embedded Vision System
-------------------------------------
Detects presence of a person/object using the laptop's webcam (OpenCV)
and sends a command over USB Serial to an ESP32 (or Arduino) to turn
an LED/buzzer ON or OFF.

Two detection modes are provided:
  1. "hog"   -> OpenCV's built-in HOG + SVM person detector (recommended,
                actually detects PEOPLE, not just any motion)
  2. "diff"  -> simple frame differencing (detects ANY moving object,
                mirrors the ESP32-CAM version of this project)

Install requirements first:
    pip install opencv-python pyserial

Usage:
    python presence_detector.py
"""

import cv2
import serial
import time
import sys

# ------------------- CONFIG -------------------
SERIAL_PORT = "COM5"          # Windows e.g. "COM5"; Linux/Mac e.g. "/dev/ttyUSB0"
BAUD_RATE = 115200
DETECTION_MODE = "hog"        # "hog" or "diff"
DIFF_THRESHOLD_PERCENT = 2.0  # only used in "diff" mode
CAMERA_INDEX = 0              # 0 = default laptop webcam

# ------------------- Serial setup -------------------
ser = None
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)  # allow ESP32 to reset after serial connect
    print(f"Connected to ESP32 on {SERIAL_PORT}")
except Exception as e:
    print(f"WARNING: Could not open serial port ({e}). "
          f"Running in webcam-only preview mode (no hardware indicator).")

def send_status(present: bool):
    """Send '1' for presence detected, '0' for clear, to ESP32."""
    if ser is not None:
        try:
            ser.write(b'1\n' if present else b'0\n')
        except Exception as e:
            print(f"Serial write failed: {e}")

# ------------------- Detection setup -------------------
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    sys.exit(1)

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

reference_gray = None
last_state = None

print("Starting detection. Press 'q' in the video window to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    present = False

    if DETECTION_MODE == "hog":
        # Resize for speed
        small = cv2.resize(frame, (640, 480))
        boxes, weights = hog.detectMultiScale(
            small, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        present = len(boxes) > 0
        for (x, y, w, h) in boxes:
            cv2.rectangle(small, (x, y), (x + w, y + h), (0, 255, 0), 2)
        display_frame = small

    else:  # "diff" mode
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if reference_gray is None:
            reference_gray = gray
            print("Captured background reference frame.")

        delta = cv2.absdiff(reference_gray, gray)
        thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1]
        changed_pixels = cv2.countNonZero(thresh)
        percent_changed = 100.0 * changed_pixels / thresh.size
        present = percent_changed > DIFF_THRESHOLD_PERCENT

        # Slowly adapt reference to lighting drift when clear
        if not present:
            reference_gray = cv2.addWeighted(reference_gray, 0.9, gray, 0.1, 0)

        display_frame = frame

    # ------------------- Indicate status -------------------
    status_text = "PRESENT" if present else "CLEAR"
    color = (0, 0, 255) if present else (0, 255, 0)
    cv2.putText(display_frame, status_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    if present != last_state:
        send_status(present)
        print(f"Status changed -> {status_text}")
        last_state = present

    cv2.imshow("Embedded Vision - Presence Detection", display_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if ser is not None:
    ser.close()
