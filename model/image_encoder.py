import cv2
import numpy as np
import os

# --- Configuration ---
IMAGE_DIR = 'faces'
ENCODING_DIR = 'encoding'

# NOTE: These model paths MUST match the paths in your main monitoring script.
DETECTOR_MODEL = 'face_detection_yunet_2023mar.onnx'
RECOGNIZER_MODEL = 'face_recognition_sface_2021dec.onnx'

try:
    # 1. Initialize YuNet Face Detector
    # We use a score_threshold of 0.8 for encoding to ensure high confidence detection
    detector = cv2.FaceDetectorYN_create(DETECTOR_MODEL, "", (0, 0), score_threshold=0.8)

    # 2. Initialize SFace Recognizer (Outputs 128D embedding)
    recognizer = cv2.FaceRecognizerSF_create(RECOGNIZER_MODEL, "")

    print("OpenCV DNN models loaded successfully for encoding generation.")

except Exception as e:
    print("FATAL ERROR: Could not initialize OpenCV DNN models.")
    print(f"Details: {e}")
    print("Please ensure you have downloaded and correctly named the two ONNX files.")
    exit()


def generate_sface_encodings():
    """
    Reads images from the IMAGE_DIR, detects faces using YuNet, aligns,
    extracts 128D SFace embeddings, and saves them to ENCODING_DIR.
    """
    if not os.path.exists(ENCODING_DIR):
        os.makedirs(ENCODING_DIR)

    if not os.path.exists(IMAGE_DIR):
        print(f"Error: Source image directory '{IMAGE_DIR}' not found.")
        return

    print(f"\nStarting encoding process from '{IMAGE_DIR}'...")

    allowed_extensions = ('.jpg', '.jpeg', '.png')

    for filename in os.listdir(IMAGE_DIR):
        if filename.lower().endswith(allowed_extensions):
            image_path = os.path.join(IMAGE_DIR, filename)

            # 1. Read the image
            img = cv2.imread(image_path)
            if img is None:
                print(f"Skipping {filename}: Could not read image.")
                continue

            # Update detector input size
            h, w, _ = img.shape
            detector.setInputSize((w, h))

            # 2. Detect faces using YuNet
            _, faces = detector.detect(img)

            if faces is None or len(faces) == 0:
                print(f"Warning: No face found in {filename} (high score_threshold). Skipping.")
                continue

            # We only use the first detected face for encoding
            face_data = faces[0]

            # 3. Align and Crop Face (Mandatory for SFace recognition)
            aligned_face = recognizer.alignCrop(img, face_data)

            if aligned_face is not None:

                # 4. Extract 128D Feature Embedding
                embedding = recognizer.feature(aligned_face)  # shape (1, 128)

                # 5. Save the new 128D embedding vector
                base_name = os.path.splitext(filename)[0]
                output_file = os.path.join(ENCODING_DIR, f"{base_name}_encoding.npy")

                # We save the raw embedding vector (1, 128)
                np.save(output_file, embedding)
                print(f"Successfully encoded and saved: {output_file} (128D)")
            else:
                print(f"Skipping {filename}: Alignment failed.")
