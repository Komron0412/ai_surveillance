import cv2
import threading
import time
import numpy as np
import os
from numpy.linalg import norm  # For L2 distance calculation
from get_video import *

# --- 1. VideoStream Class (Thread-safe for concurrency) ---
class VideoStream:
    """A threaded class to read video frames quickly without blocking the main loop."""

    def __init__(self, src):
        self.stream = cv2.VideoCapture(src)

        if not self.stream.isOpened():
            raise IOError(f"Cannot open video source: {src}")

        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False
        self.thread = threading.Thread(target=self.update, args=())

    def start(self):
        self.thread.start()
        return self

    def update(self):
        while not self.stopped:
            (self.grabbed, self.frame) = self.stream.read()

            # If reading failed (end of video file), stop and exit thread
            if not self.grabbed:
                self.stopped = True
                break

            time.sleep(0.05)  # Small delay to prevent 100% CPU utilization on I/O loop

    def read(self):
        if self.stopped:
            return None
        return self.frame

    def stop(self):
        self.stopped = True
        if threading.current_thread() != self.thread:
            self.thread.join()
        self.stream.release()


# --- 2. OpenCV DNN Model Initialization ---
# NOTE: Ensure these ONNX files are downloaded and placed in the script's directory.
DETECTOR_MODEL = 'face_detection_yunet_2023mar.onnx'
RECOGNIZER_MODEL = 'face_recognition_sface_2021dec.onnx'

try:
    # 1. Initialize YuNet Face Detector
    # The score_threshold is the minimum confidence needed to consider a detection valid.
    detector = cv2.FaceDetectorYN_create(DETECTOR_MODEL, "", (0, 0), score_threshold=0.6)

    # 2. Initialize SFace Recognizer (Outputs 128D embedding)
    # The 'sface' model typically outputs 128-dimensional vectors.
    recognizer = cv2.FaceRecognizerSF_create(RECOGNIZER_MODEL, "")

    # Use L2 norm distance (Euclidean distance) for comparison
    # SFace documentation suggests L2 for Euclidean embeddings.
    DISTANCE_THRESHOLD = 12 # Use L2 distance threshold for 128D FaceNet/SFace (1.1-1.2 is common)

    print("OpenCV DNN (YuNet + SFace) models loaded successfully.")
    print(f"Using L2 distance threshold: {DISTANCE_THRESHOLD}")

except Exception as e:
    print(f"Error initializing OpenCV DNN models. Did you download '{DETECTOR_MODEL}' and '{RECOGNIZER_MODEL}'?")
    print(f"Details: {e}")
    exit()


# --- 3. Encoding Loading Utility (128D Compatible) ---
def load_encodings(encodings_path='encoding'):
    known_encodings = []
    class_names = []

    if not os.path.isdir(encodings_path):
        print(f"Warning: Encoding path '{encodings_path}' not found.")
        return np.array([]), []

    for file in os.listdir(encodings_path):
        if file.endswith("_encoding.npy"):
            try:
                class_name = file.split('_encoding.npy')[0]
                encoding = np.load(os.path.join(encodings_path, file))

                # We expect 128-D vectors for SFace/FaceNet-like models
                if encoding.shape[-1] != 128:
                    print(f"Warning: '{file}' is {encoding.shape[-1]}D, expected 128D for SFace. Skipping.")
                    continue

                known_encodings.append(encoding.flatten())  # Ensure it's 1D
                class_names.append(class_name)
            except Exception as e:
                print(f"Error loading {file}: {e}")

    if known_encodings:
        known_encodings = np.vstack(known_encodings)
        print(f"Loaded classes: {class_names}")
    else:
        print("No valid 128D encodings found.")

    return known_encodings, class_names


# Load encodings once at startup
known_encodings, class_names = load_encodings('encoding')


# --- 4. OpenCV DNN Processing Function ---
def find_and_display(frame, known_encodings, class_names):
    """
    Performs face recognition using YuNet (detector) and SFace (recognizer).
    """
    is_detected = False
    name_detected = None
    detection_frame = frame.copy()

    # 1. Update detector input size (YuNet needs this for every frame size change)
    h, w, _ = frame.shape
    detector.setInputSize((w, h))

    # 2. Detect faces
    # faces will contain a tuple: (result_flag, face_data)
    _, faces = detector.detect(frame)

    if faces is not None:
        for face in faces:
            name = "Unknown"

            # The face data returned by YuNet is a numpy array for a single face:
            # [bbox_x1, bbox_y1, bbox_width, bbox_height, score, landmark_x1, landmark_y1, ...]
            bbox = face[:4].astype(int)  # [x1, y1, w, h]

            # 3. Align and Crop Face
            # SFace recognition requires alignment, which YuNet data facilitates.
            aligned_face = recognizer.alignCrop(frame, face)

            if aligned_face is not None:

                # 4. Extract 128D Feature Embedding
                current_encoding = recognizer.feature(aligned_face)  # shape (1, 128)

                if known_encodings.size > 0:

                    # 5. Calculate L2 Distance (Euclidean Distance)
                    # Use L2 distance for FaceNet/SFace embeddings
                    distances = norm(known_encodings - current_encoding, axis=1)

                    min_distance_index = np.argmin(distances)
                    min_distance = distances[min_distance_index]
                    # --- DIAGNOSTIC PRINT LINE ---
                    predicted_name = class_names[min_distance_index].upper()
                    print(
                        f"Nearest Known Face: {predicted_name}, L2 Distance: {min_distance:.4f}, Threshold: {DISTANCE_THRESHOLD}")

                    # 6. Compare with threshold
                    if min_distance < DISTANCE_THRESHOLD:
                        name = class_names[min_distance_index].upper()
                        is_detected = True
                        name_detected = name

            # Draw Bounding Box (YuNet gives x, y, w, h)
            x, y, w_box, h_box = bbox

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

            # Bounding box
            cv2.rectangle(detection_frame, (x, y), (x + w_box, y + h_box), color, 2)
            # Label background
            cv2.rectangle(detection_frame, (x, y + h_box - 30), (x + w_box, y + h_box), color, cv2.FILLED)
            # Label text
            cv2.putText(detection_frame, name, (x + 6, y + h_box - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

    return is_detected, name_detected, detection_frame


# --- 5. Main Monitoring Loop ---
def main_monitoring_loop():
    # 1. Determine Sources Based on Global Switch
    if USE_CAMERA:
        # Using Camera: Try connecting to a fixed set of indices (0, 1, 2)
        # We use a list comprehension to initialize attempts for cameras 0, 1, 2
        print("Mode: Using Live Cameras (0, 1, 2...)")
        sources_list = [0, 1, 2]  # Try up to three cameras
    else:
        # Using Directory: Dynamically find all video files
        sources_list = get_video_sources(VIDEO_DIR)
        print(f"Mode: Using Directory Videos. Found {len(sources_list)} videos.")

    if not sources_list:
        print("No sources found to monitor. Exiting.")
        return

    # 2. Initialize and Start Camera/Video Threads
    # cam_threads will store the active VideoStream objects
    cam_threads = []

    for src in sources_list:
        try:
            # The VideoStream class handles both file paths (str) and camera indices (int)
            cam = VideoStream(src=src).start()
            cam_threads.append(cam)
        except IOError as e:
            # Handle cases where a video file is corrupt or a camera index is unavailable
            print(f"Warning: Could not initialize source {src}. Skipping. Error: {e}")
            continue

    if not cam_threads:
        print("No camera streams could be successfully started. Exiting.")
        return

    time.sleep(2.0)  # Give threads time to stabilize

    # --- Start Monitoring ---
    popup_open = False

    while True:
        active_frames = []
        all_streams_ended = True

        # 3. Read Frames from ALL Active Threads
        for cam in cam_threads:
            frame = cam.read()
            if frame is not None:
                active_frames.append(frame)
                all_streams_ended = False  # At least one stream is still active
            else:
                active_frames.append(None)  # Keep None as placeholder for display logic

        # 4. Handle Quit (Press 'q')
        key = cv2.waitKey(1)
        if key & 0xFF == ord('q'):
            break

        # 5. Check if all streams have ended (only relevant for video files)
        if not USE_CAMERA and all_streams_ended:
            print("All video sources ended.")
            break

        detections = []

        # 6. Process and Display Frames
        for i, frame in enumerate(active_frames):
            # Use the original source index/path for the window name
            source_name = sources_list[i] if USE_CAMERA else os.path.basename(sources_list[i])
            window_name = f"Source {i + 1}: {source_name}"

            if frame is not None:
                # *** MAIN PROCESSING CALL ***
                detected, name, processed_frame = find_and_display(frame, known_encodings, class_names)

                detections.append((detected, name, processed_frame, source_name))
                cv2.imshow(window_name, processed_frame)
            else:
                # If stream ended (only happens for files), close its window
                if not USE_CAMERA and cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1:
                    cv2.destroyWindow(window_name)

        # 7. Dedicated Popup Window Logic (Alert) - Remains the same
        current_detection = False
        for detected, name, p_frame, source in detections:
            if detected:
                current_detection = True
                if not popup_open:
                    popup_open = True
                    popup_text = f"🚨 DETECTED: {name} from {os.path.basename(str(source))} 🚨"
                    popup_frame = p_frame.copy()
                    cv2.putText(popup_frame, popup_text, (5, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 2)
                    cv2.imshow("DETECTION_ALERT", popup_frame)
                    break

        if popup_open and not current_detection:
            if cv2.getWindowProperty("DETECTION_ALERT", cv2.WND_PROP_VISIBLE) >= 1:
                cv2.destroyWindow("DETECTION_ALERT")
            popup_open = False

    # 8. Stop Threads and Release Resources
    for cam in cam_threads:
        cam.stop()
    cv2.destroyAllWindows()



if __name__ == '__main__':
    main_monitoring_loop()
