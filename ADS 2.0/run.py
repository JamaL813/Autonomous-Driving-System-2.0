import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
import cv2
import numpy as np
import os
import threading
import time
import model
import lane_detection
import vehicle_detection

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

sess = tf.InteractiveSession()
saver = tf.train.Saver()

try:
    saver.restore(sess, "save/model.ckpt")
    print("Model restored successfully.")
except Exception as e:
    print(f"Error loading model: {e}")

img_steering = cv2.imread("SW/steering_wheel_image.jpg")
if img_steering is None:
    img_steering = np.zeros((200, 200, 3), dtype=np.uint8)
rows, cols = img_steering.shape[:2] 

cap = cv2.VideoCapture("demo/run.mp4")

# Get original video FPS (usually 30)
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0: fps = 30
frame_delay = 1.0 / fps

# Threading Variables
latest_annotated_frame = None
latest_angle = 0
alpha = 0.2
lock = threading.Lock()
is_processing = False


def process_ai(frame_to_process):
    global latest_annotated_frame, latest_angle, is_processing
    try:
        temp_frame = lane_detection.detect_lanes(frame_to_process)
        temp_frame = vehicle_detection.detect_vehicles(temp_frame)

        height, width, _ = frame_to_process.shape
        frame_crop = frame_to_process[int(height * 0.55):height, :]
        frame_crop = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2YUV)
        image_input = cv2.resize(frame_crop, (200, 66)) / 255.0

        raw_output = model.y.eval(session=sess, feed_dict={model.x: [image_input], model.keep_prob: 1.0})
        degrees = raw_output[0][0] * 180 / np.pi

        with lock:
            latest_angle = alpha * degrees + (1 - alpha) * latest_angle
            latest_annotated_frame = temp_frame
    finally:
        is_processing = False


# --- MAIN LOOP ---
while cap.isOpened():
    start_time = time.time()  # Start clock for this frame

    ret, frame = cap.read()
    if not ret:
        break

    if not is_processing:
        is_processing = True
        t = threading.Thread(target=process_ai, args=(frame.copy(),), daemon=True)
        t.start()

    with lock:
        display_frame = latest_annotated_frame if latest_annotated_frame is not None else frame
        current_angle = latest_angle

    # Draw UI
    cv2.putText(display_frame, f"Steering: {current_angle:.2f} deg",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), -current_angle, 1)
    dst_steering = cv2.warpAffine(img_steering, M, (cols, rows))

    cv2.imshow("Self-Driving Simulation", display_frame)
    cv2.imshow("Steering Wheel", dst_steering)

    # --- SPEED CONTROL ---
    # Calculate how long the processing took and sleep the remainder
    processing_time = time.time() - start_time
    sleep_time = max(1, int((frame_delay - processing_time) * 1000))

    if cv2.waitKey(sleep_time) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()