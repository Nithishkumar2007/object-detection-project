"""
Laptop-Webcam Embedded Vision System — Object Identification
---------------------------------------------------------------
Upgrade from simple presence/motion detection: this version actually
identifies WHAT the object is (person, bottle, chair, cell phone,
laptop, dog, car, etc.) using OpenCV's DNN module with a pretrained
MobileNet-SSD model, and sends the detected object's NAME to the
ESP32 over serial.

Install requirements first:
    pip install opencv-python pyserial

Place these two model files in the SAME folder as this script:
    MobileNetSSD_deploy.prototxt
    MobileNetSSD_deploy.caffemodel

Usage:
    python object_detector.py
"""

import cv2
import serial
import time
import sys
import os

# ------------------- CONFIG -------------------
SERIAL_PORT = "COM5"          # change to your ESP32's actual COM port
BAUD_RATE = 115200
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.5     # minimum confidence to accept a detection
SEND_INTERVAL_MS = 1000        # don't spam serial faster than this

PROTOTXT = "MobileNetSSD_deploy.prototxt"
MODEL = "MobileNetSSD_deploy.caffemodel"

# The 20 object classes MobileNet-SSD was trained on (COCO/VOC subset)
CLASS_NAMES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair",
    "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

# ------------------- Sanity checks -------------------
if not os.path.exists(PROTOTXT) or not os.path.exists(MODEL):
    print(f"ERROR: Model files not found. Make sure '{PROTOTXT}' and "
          f"'{MODEL}' are in the same folder as this script.")
    sys.exit(1)

# ------------------- Serial setup -------------------
ser = None
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)
    print(f"Connected to ESP32 on {SERIAL_PORT}")
except Exception as e:
    print(f"WARNING: Could not open serial port ({e}). "
          f"Running in webcam-only preview mode (no hardware indicator).")

def send_object_name(name: str):
    """Send the detected object's name (as text) to the ESP32."""
    if ser is not None:
        try:
            ser.write((name + "\n").encode('utf-8'))
        except Exception as e:
            print(f"Serial write failed: {e}")

# ------------------- Load the model -------------------
print("Loading object detection model...")
net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
print("Model loaded.")

# ------------------- Camera setup -------------------
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    sys.exit(1)

last_sent_name = None
last_sent_time = 0

print("Starting object identification. Press 'q' in the video window to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    (h, w) = frame.shape[:2]

    # Prepare the frame for the network (MobileNet-SSD expects 300x300)
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5
    )
    net.setInput(blob)
    detections = net.forward()

    detected_this_frame = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > CONFIDENCE_THRESHOLD:
            class_id = int(detections[0, 0, i, 1])
            if class_id >= len(CLASS_NAMES):
                continue
            label_name = CLASS_NAMES[class_id]
            detected_this_frame.append(label_name)

            # Draw bounding box + label on screen
            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            (startX, startY, endX, endY) = box.astype("int")
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
            text = f"{label_name}: {confidence*100:.1f}%"
            cv2.putText(frame, text, (startX, max(startY - 10, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # ------------------- Send result to ESP32 -------------------
    now = time.time() * 1000
    if detected_this_frame:
        # Send the most confident / first detected object name
        primary_name = detected_this_frame[0]
        if primary_name != last_sent_name or (now - last_sent_time) > SEND_INTERVAL_MS:
            send_object_name(primary_name)
            print(f"Detected: {primary_name}")
            last_sent_name = primary_name
            last_sent_time = now
    else:
        if last_sent_name != "none" and (now - last_sent_time) > SEND_INTERVAL_MS:
            send_object_name("none")
            print("Detected: none (area clear)")
            last_sent_name = "none"
            last_sent_time = now

    cv2.imshow("Embedded Vision - Object Identification", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if ser is not None:
    ser.close()
