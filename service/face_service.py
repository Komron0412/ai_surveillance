import cv2
import numpy as np
import os
from typing import Optional
import sys

# Add parent directory to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from database.db import add_face_encoding, get_all_face_encodings
from config.recognition_config import get_config

# Model paths
DETECTOR_MODEL = os.path.join(project_root, 'model', 'trained_model', 'face_detection_yunet_2023mar.onnx')
RECOGNIZER_MODEL = os.path.join(project_root, 'model', 'trained_model', 'face_recognition_sface_2021dec.onnx')

# Initialize models for encoding
detector = None
recognizer = None


def initialize_encoding_models():
    """Initialize models for face encoding"""
    global detector, recognizer
    
    if detector is not None and recognizer is not None:
        return True
    
    try:
        config = get_config()
        # Use higher threshold for encoding to ensure quality
        score_threshold = max(config.get('detection_score_threshold', 0.6), 0.8)
        detector = cv2.FaceDetectorYN_create(DETECTOR_MODEL, "", (0, 0), score_threshold=score_threshold)
        recognizer = cv2.FaceRecognizerSF_create(RECOGNIZER_MODEL, "")
        print("Encoding models initialized successfully")
        return True
    except Exception as e:
        print(f"Error initializing encoding models: {e}")
        return False


def extract_face_encoding(image: np.ndarray) -> Optional[np.ndarray]:
    """Extract face encoding from an image"""
    if not initialize_encoding_models():
        return None
    
    try:
        h, w, _ = image.shape
        detector.setInputSize((w, h))
        
        # Detect faces
        _, faces = detector.detect(image)
        
        if faces is None or len(faces) == 0:
            return None
        
        # Use the first detected face
        face_data = faces[0]
        
        # Align and crop face
        aligned_face = recognizer.alignCrop(image, face_data)
        
        if aligned_face is not None:
            # Extract 128D feature embedding
            embedding = recognizer.feature(aligned_face)  # shape (1, 128)
            return embedding
        
        return None
    except Exception as e:
        print(f"Error extracting face encoding: {e}")
        return None


def process_uploaded_image(image_bytes: bytes, label: str, save_path: Optional[str] = None) -> dict:
    """Process uploaded image and save encoding to database"""
    try:
        # Convert bytes to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return {'success': False, 'error': 'Invalid image format'}
        
        # Extract face encoding
        encoding = extract_face_encoding(image)
        
        if encoding is None:
            return {'success': False, 'error': 'No face detected in image'}
        
        # Save image if path provided
        image_path = None
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, image)
            image_path = save_path
        
        # Save to database
        success = add_face_encoding(label, encoding, image_path)
        
        if success:
            return {
                'success': True,
                'label': label,
                'message': f'Face encoding saved for {label}'
            }
        else:
            return {'success': False, 'error': 'Failed to save to database'}
            
    except Exception as e:
        return {'success': False, 'error': str(e)}


def reload_encodings():
    """Reload encodings from database"""
    # This will be called after adding new encodings to refresh the in-memory cache
    from service.video_stream_service import initialize_models
    return initialize_models()

