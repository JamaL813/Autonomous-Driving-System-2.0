import cv2
import numpy as np
from ultralytics import YOLO

# Load the Nano version of YOLOv8
model = YOLO('yolov8n.pt')


def detect_vehicles(frame):
    """
    Changes object box to RED when nearby and updates top-right status to ALERT.
    """
    results = model(frame, stream=True, classes=[0, 2, 3, 5, 7, 9, 11], conf=0.35, verbose=False)

    annotated_frame = frame.copy()
    height, width, _ = frame.shape

    # --- PROXIMITY THRESHOLD ---
    nearby_threshold = int(height * 0.75)

    # Initial status logic
    final_status = "STATUS: CLEAR"
    status_color = (0, 255, 0)  # Green
    threat_detected = False  # Flag to check if any object is RED

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # 1. ASSIGN BASE COLORS & TRAFFIC LOGIC
            if cls == 0:
                color = (0, 255, 255)  # Yellow for Pedestrians
                label_name = "PEDESTRIAN"
            elif cls == 9:  # Traffic Light
                color = (255, 255, 255)
                light_crop = frame[y1:y2, x1:x2]
                if light_crop.size > 0:
                    avg_c = np.mean(light_crop, axis=(0, 1))
                    if avg_c[2] > avg_c[1]:  # Red Light detected
                        label_name = "LIGHT: RED"
                        color = (0, 0, 255)
                        if not threat_detected:  # Traffic rules apply if no physical threat
                            final_status = "STATUS: STOPPING"
                            status_color = (0, 0, 255)
                    else:
                        label_name = "LIGHT: GREEN"
                        color = (0, 255, 0)
            elif cls == 11:  # Stop Sign
                color = (0, 0, 255)
                label_name = "STOP SIGN"
                if not threat_detected:
                    final_status = "ACTION: BRAKE"
                    status_color = (0, 0, 255)
            else:
                color = (255, 0, 0)  # Blue for Vehicles
                label_name = model.names[cls].upper()

            # 2. PROXIMITY COLOR OVERRIDE & ALERT TRIGGER
            if y2 > nearby_threshold:
                color = (0, 0, 255)  # Force Box to Red
                label_name = f"NEARBY {model.names[cls].upper()}"

                # Update status to ALERT because a box is red
                final_status = "!!! ALERT !!!"
                status_color = (0, 0, 255)
                threat_detected = True

            # 3. DRAWING
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            label_text = f"{label_name} {conf:.2f}"
            (w_lbl, h_lbl), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated_frame, (x1, y1 - 25), (x1 + w_lbl, y1), color, -1)

            text_color = (0, 0, 0) if (cls == 0 and y2 <= nearby_threshold) else (255, 255, 255)
            cv2.putText(annotated_frame, label_text, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)

    # --- TOP RIGHT STATUS UI ---
    font = cv2.FONT_HERSHEY_DUPLEX
    (text_w, text_h), _ = cv2.getTextSize(final_status, font, 1, 2)
    text_x, text_y = width - text_w - 30, 60
    cv2.rectangle(annotated_frame, (text_x - 15, text_y - 40), (width - 10, text_y + 15), (0, 0, 0), -1)
    cv2.putText(annotated_frame, final_status, (text_x, text_y), font, 1, status_color, 2)

    return annotated_frame