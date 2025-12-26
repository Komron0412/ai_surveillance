import cv2
import threading
import time
import numpy as np
import os
from numpy.linalg import norm
from typing import Optional, Dict, Tuple
import sys
from collections import deque

# Add parent directory to path to import model files
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from model.get_video import get_video_sources, USE_CAMERA, VIDEO_DIR

# Model paths - use absolute paths
DETECTOR_MODEL = os.path.join(project_root, 'model', 'trained_model', 'face_detection_yunet_2023mar.onnx')
RECOGNIZER_MODEL = os.path.join(project_root, 'model', 'trained_model', 'face_recognition_sface_2021dec.onnx')

# Import configuration
from config.recognition_config import get_config, load_config

# Initialize models
detector = None
recognizer = None
known_encodings = None
class_names = None
# Thread lock for model access (OpenCV DNN models are not thread-safe)
model_lock = threading.Lock()

# ===== PERFORMANCE OPTIMIZATIONS =====
# Frame skip counter for each source
_frame_skip_counters: Dict[str, int] = {}
_frame_skip_interval = 2  # Process every Nth frame (1 = all, 2 = every other, 3 = every third)

# Recognition result cache (source_id -> (timestamp, results))
_recognition_cache: Dict[str, Tuple[float, list]] = {}
_cache_ttl = 0.5  # Cache results for 0.5 seconds

# Max processing resolution (downscale large frames)
MAX_PROCESS_WIDTH = 640
MAX_PROCESS_HEIGHT = 480

# Last processed frame cache for smooth streaming
_last_processed_frames: Dict[str, np.ndarray] = {}

def get_optimized_frame(frame: np.ndarray, source_id: str = "default") -> Tuple[np.ndarray, bool]:
    """
    Optimize frame for processing - downscale if needed.
    Returns (optimized_frame, was_scaled)
    """
    h, w = frame.shape[:2]
    
    # Check if downscaling needed
    if w > MAX_PROCESS_WIDTH or h > MAX_PROCESS_HEIGHT:
        scale = min(MAX_PROCESS_WIDTH / w, MAX_PROCESS_HEIGHT / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR), True
    
    return frame, False

def should_process_frame(source_id: str = "default") -> bool:
    """Check if this frame should be processed based on skip interval"""
    global _frame_skip_counters
    
    if source_id not in _frame_skip_counters:
        _frame_skip_counters[source_id] = 0
    
    _frame_skip_counters[source_id] += 1
    
    if _frame_skip_counters[source_id] >= _frame_skip_interval:
        _frame_skip_counters[source_id] = 0
        return True
    return False

def get_cached_results(source_id: str) -> Optional[list]:
    """Get cached recognition results if still valid"""
    if source_id in _recognition_cache:
        timestamp, results = _recognition_cache[source_id]
        if time.time() - timestamp < _cache_ttl:
            return results
    return None

def cache_results(source_id: str, results: list):
    """Cache recognition results"""
    _recognition_cache[source_id] = (time.time(), results)

# Load configuration
load_config()


def initialize_models():
    """Initialize face detection and recognition models"""
    global detector, recognizer, known_encodings, class_names
    
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        config = get_config()
        
        logger.info("Initializing face detection and recognition models...")
        logger.info(f"Detector model: {DETECTOR_MODEL}")
        logger.info(f"Recognizer model: {RECOGNIZER_MODEL}")
        
        # Initialize YuNet Face Detector with configurable threshold
        detection_threshold = config.get('detection_score_threshold', 0.6)
        nms_threshold = config.get('nms_threshold', 0.4)
        logger.info(f"Creating face detector with score threshold: {detection_threshold}, NMS threshold: {nms_threshold}")
        
        detector = cv2.FaceDetectorYN_create(
            DETECTOR_MODEL, "", 
            (0, 0), 
            score_threshold=detection_threshold,
            nms_threshold=nms_threshold
        )
        logger.info("✓ Face detector initialized")
        
        # Initialize SFace Recognizer
        logger.info("Creating face recognizer...")
        recognizer = cv2.FaceRecognizerSF_create(RECOGNIZER_MODEL, "")
        logger.info("✓ Face recognizer initialized")
        
        # Load encodings from database first, then fallback to file system
        logger.info("Loading face encodings from database...")
        try:
            from database.db import get_all_face_encodings
            config = get_config()
            use_average = config.get('use_average_encoding', True)
            known_encodings, class_names = get_all_face_encodings(use_average=use_average)
            if known_encodings.size > 0:
                print(f"Loaded {len(class_names)} encodings from database: {class_names}")
                logger.info(f"✓ Loaded {len(class_names)} encodings from database")
                logger.info(f"Labels: {class_names}")
                if use_average:
                    print("Using averaged encodings for better accuracy")
                    logger.info("Using averaged encodings for better accuracy")
            else:
                logger.info("No encodings in database, trying file system...")
                # Fallback to file system
                known_encodings, class_names = load_encodings('encoding')
                if known_encodings.size > 0:
                    logger.info(f"✓ Loaded {len(class_names)} encodings from file system")
        except Exception as e:
            logger.warning(f"Error loading from database, using file system: {e}")
            print(f"Error loading from database, using file system: {e}")
            known_encodings, class_names = load_encodings('encoding')
            if known_encodings.size > 0:
                logger.info(f"✓ Loaded {len(class_names)} encodings from file system")
        
        print("Models initialized successfully")
        logger.info("✓ All models initialized and ready")
        return True
    except Exception as e:
        error_msg = f"Error initializing models: {e}"
        print(error_msg)
        logger.error(error_msg)
        import traceback
        traceback.print_exc()
        return False


def load_encodings(encodings_path='encoding'):
    """Load face encodings from directory"""
    # Use absolute path if relative
    if not os.path.isabs(encodings_path):
        encodings_path = os.path.join(project_root, encodings_path)
    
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
                
                if encoding.shape[-1] != 128:
                    print(f"Warning: '{file}' is {encoding.shape[-1]}D, expected 128D. Skipping.")
                    continue
                
                known_encodings.append(encoding.flatten())
                class_names.append(class_name)
            except Exception as e:
                print(f"Error loading {file}: {e}")
    
    if known_encodings:
        known_encodings = np.vstack(known_encodings)
        print(f"Loaded classes: {class_names}")
    else:
        print("No valid 128D encodings found.")
    
    return known_encodings, class_names


def process_frame(frame, search_name: Optional[str] = None, return_metadata: bool = False, show_diagnostics: bool = False):
    """Process a single frame with face detection and recognition
    
    Args:
        frame: Input frame
        search_name: Optional name to search for. If provided, only frames with this person are returned.
        return_metadata: If True, return additional metadata about detections
    
    Returns:
        tuple: (processed_frame, is_detected, name_detected, should_show) or
               (processed_frame, is_detected, name_detected, should_show, metadata) if return_metadata=True
        should_show: True if frame should be shown (based on search filter)
        metadata: Dict with model data (faces detected, distances, etc.)
    """
    if detector is None or recognizer is None:
        if return_metadata:
            return frame, False, None, True, {}
        return frame, False, None, True
    
    # Validate frame
    if frame is None or frame.size == 0:
        if return_metadata:
            return frame, False, None, True, {}
        return frame, False, None, True
    
    # Initialize metadata
    metadata = {
        'faces_detected': 0,
        'faces_recognized': 0,
        'faces_unknown': 0,
        'detections': []
    }
    
    is_detected = False
    name_detected = None
    should_show = True
    detection_frame = frame.copy()
    
    # Use thread lock for model access (OpenCV DNN is not thread-safe)
    with model_lock:
        try:
            # Update detector input size
            h, w, _ = frame.shape
            detector.setInputSize((w, h))
            
            # Detect faces
            _, faces = detector.detect(frame)
        except Exception as e:
            print(f"Error in face detection: {e}")
            if return_metadata:
                return detection_frame, False, None, True, {'faces_detected': 0, 'faces_recognized': 0, 'faces_unknown': 0, 'detections': []}
            return detection_frame, False, None, True
    
    if faces is not None and len(faces) > 0:
        found_search_person = False
        
        for face in faces:
            try:
                name = "Unknown"
                min_distance = None
                nearest_face_name = None
                
                # Validate and extract bbox - ensure we have valid values
                if len(face) < 4:
                    continue
                
                bbox_raw = face[:4]
                # Check for NaN or invalid values
                if np.any(np.isnan(bbox_raw)) or np.any(np.isinf(bbox_raw)):
                    continue
                
                # Convert to int and validate
                bbox = bbox_raw.astype(int)
                x, y, w_box, h_box = bbox
                
                # Validate bbox values
                if w_box <= 0 or h_box <= 0 or x < 0 or y < 0:
                    continue
                
                # Check if bbox is within frame bounds
                h, w = frame.shape[:2]
                if x >= w or y >= h:
                    continue
                
                # Quality check: face size validation
                config = get_config()
                min_face_size = config.get('min_face_size', 50)
                max_face_size = config.get('max_face_size', 2000)
                face_size = max(w_box, h_box)
                
                if face_size < min_face_size or face_size > max_face_size:
                    continue  # Skip faces that are too small or too large
                
                # Ensure coordinates don't exceed frame
                x = max(0, min(x, w - 1))
                y = max(0, min(y, h - 1))
                w_box = min(w_box, w - x)
                h_box = min(h_box, h - y)
                
                if w_box <= 0 or h_box <= 0:
                    continue
                
                # Align and crop face (within lock)
                with model_lock:
                    try:
                        aligned_face = recognizer.alignCrop(frame, face)
                    except Exception as e:
                        print(f"Error in alignCrop: {e}")
                        aligned_face = None
                
                if aligned_face is not None:
                    # Extract 128D feature embedding (within lock)
                    with model_lock:
                        try:
                            current_encoding = recognizer.feature(aligned_face)
                        except Exception as e:
                            print(f"Error in feature extraction: {e}")
                            current_encoding = None
                    
                    if current_encoding is not None and known_encodings is not None and known_encodings.size > 0:
                        try:
                            config = get_config()
                            
                            # Calculate L2 distance
                            distances = norm(known_encodings - current_encoding, axis=1)
                            
                            # Get top K matches
                            top_k = config.get('top_k_matches', 3)
                            top_k_indices = np.argsort(distances)[:min(top_k, len(distances))]
                            
                            # Get best match - ALWAYS store for display
                            min_distance_index = top_k_indices[0]
                            min_distance = distances[min_distance_index]
                            nearest_face_name = class_names[min_distance_index].upper()
                            
                            # Apply thresholds (default matches model/OpenCV DNN + YuNet + SFace.py)
                            distance_threshold = config.get('distance_threshold', 12.0)
                            confidence_threshold = config.get('confidence_threshold', 0.85)
                            
                            # Calculate confidence (inverse of normalized distance)
                            # For distance range 10-15, adjust confidence calculation
                            # Distance 10 = high confidence, distance 15 = low confidence
                            # Use distance_threshold as the reference point
                            min_reasonable_distance = 8.0  # Best case distance
                            max_reasonable_distance = 18.0  # Worst case distance
                            
                            # Normalize distance to 0-1 range based on actual distance range
                            if min_distance <= min_reasonable_distance:
                                normalized_distance = 0.0  # Perfect match
                            elif min_distance >= max_reasonable_distance:
                                normalized_distance = 1.0  # Very poor match
                            else:
                                # Linear interpolation between min and max
                                normalized_distance = (min_distance - min_reasonable_distance) / (max_reasonable_distance - min_reasonable_distance)
                            
                            confidence = 1.0 - normalized_distance
                            
                            # Store metadata for this face
                            face_metadata = {
                                'nearest_match': nearest_face_name,
                                'distance': float(min_distance),
                                'confidence': float(confidence),
                                'distance_threshold': float(distance_threshold),
                                'matched': bool(min_distance <= distance_threshold)  # Convert to native Python bool
                            }
                            
                            # Get top 3 matches for display
                            if len(top_k_indices) > 1:
                                top_matches = []
                                for idx in top_k_indices[:3]:
                                    top_matches.append({
                                        'name': class_names[idx].upper(),
                                        'distance': float(distances[idx])
                                    })
                                face_metadata['top_matches'] = top_matches
                            
                            # Check if match meets distance threshold
                            # For distance-based matching, we primarily use distance threshold
                            # Confidence is informational but not a hard requirement
                            # Use <= to include matches at exactly the threshold
                            if min_distance <= distance_threshold:
                                # Additional validation: check if other top matches are significantly worse
                                should_match = True
                                if len(top_k_indices) > 1:
                                    second_best_distance = distances[top_k_indices[1]]
                                    distance_gap = second_best_distance - min_distance
                                    
                                    # Require significant gap for better accuracy (adjusted for 10-15 range)
                                    # Only reject if gap is very small AND distance is very close to threshold
                                    if distance_gap < 1.0:  # If second best is very close (less than 1.0 difference)
                                        if min_distance > distance_threshold * 0.95:  # Only reject if very close to threshold (95% of threshold)
                                            should_match = False
                                            # print(f"Rejected match: gap too small ({distance_gap:.2f}) and distance too close to threshold ({min_distance:.2f} vs {distance_threshold:.2f})")
                                
                                if should_match:
                                    name = nearest_face_name
                                    is_detected = True
                                    name_detected = name
                                    
                                    # Check if this is the person we're searching for
                                    if search_name and name.upper() == search_name.upper():
                                        found_search_person = True
                                    
                                    # Print diagnostic info for debugging
                                    # print(f"✓ Match: {name}, Distance: {min_distance:.4f}, Threshold: {distance_threshold:.2f}, Confidence: {confidence:.2%}")
                            else:
                                a=1
                                # Distance exceeds threshold - print for debugging
                                # print(f"✗ No match: Nearest: {nearest_face_name}, Distance: {min_distance:.4f} > Threshold: {distance_threshold:.2f}")
                        except Exception as e:
                            print(f"Error in face recognition: {e}")
                
                # Draw bounding box with validated coordinates
                # Use futuristic neon colors matching app design
                # Cyan/Blue for recognized faces, Magenta/Pink for unknown
                if name != "Unknown":
                    # Recognized person: Cyan neon (#00f3ff = RGB 0, 243, 255)
                    color = (255, 243, 0)  # BGR format: (B, G, R)
                else:
                    # Unknown person: Magenta/Pink neon (#ff00ff = RGB 255, 0, 255)
                    color = (255, 0, 255)  # BGR format: (B, G, R)
                
                # Highlight if it's the searched person - use bright yellow/cyan
                if search_name and name.upper() == search_name.upper():
                    # Bright cyan/yellow for searched person (#ffff00 = RGB 255, 255, 0)
                    color = (0, 255, 255)  # BGR format: Bright cyan
                    # Draw thicker border
                    cv2.rectangle(detection_frame, (int(x), int(y)), (int(x + w_box), int(y + h_box)), color, 4)
                else:
                    cv2.rectangle(detection_frame, (int(x), int(y)), (int(x + w_box), int(y + h_box)), color, 2)
                
                # Label background
                label_y = int(y + h_box - 30)
                label_y = max(0, min(label_y, h - 1))
                label_h = min(30, h - label_y)
                if label_h > 0:
                    cv2.rectangle(detection_frame, (int(x), label_y), (int(x + w_box), int(y + h_box)), color, cv2.FILLED)
                    # Label text
                    cv2.putText(detection_frame, name, (int(x + 6), int(y + h_box - 6)), 
                               cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)
                
                # Display min distance and nearest face info above the bounding box
                if min_distance is not None and nearest_face_name is not None:
                    try:
                        config = get_config()
                        distance_threshold = config.get('distance_threshold', 12.0)
                        
                        # Info text above bounding box - show more details when paused
                        info_y = max(15, int(y - 10))
                        if show_diagnostics:
                            # Show full diagnostic info when paused
                            info_text = f"Nearest: {nearest_face_name}"
                            info_text2 = f"Dist: {min_distance:.2f} | Threshold: {distance_threshold:.2f}"
                            
                            # Get text size for background
                            font = cv2.FONT_HERSHEY_SIMPLEX
                            font_scale = 0.5
                            thickness = 1
                            (text_width1, text_height1), _ = cv2.getTextSize(info_text, font, font_scale, thickness)
                            (text_width2, text_height2), _ = cv2.getTextSize(info_text2, font, font_scale, thickness)
                            text_width = max(text_width1, text_width2)
                            text_height = text_height1 + text_height2 + 5
                            
                            # Draw semi-transparent background for text
                            bg_x1 = int(x)
                            bg_y1 = max(0, int(y - text_height - 12))
                            bg_x2 = int(x + text_width + 10)
                            bg_y2 = int(y)
                            
                            # Create overlay for semi-transparent background
                            overlay = detection_frame.copy()
                            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
                            cv2.addWeighted(overlay, 0.7, detection_frame, 0.3, 0, detection_frame)
                            
                            # Draw text in cyan color to match app theme
                            text_color = (255, 243, 0)  # BGR: Cyan neon
                            cv2.putText(detection_frame, info_text, (int(x + 5), int(y - text_height2 - 5)), 
                                       font, font_scale, text_color, thickness, cv2.LINE_AA)
                            cv2.putText(detection_frame, info_text2, (int(x + 5), int(y - 5)), 
                                       font, font_scale, text_color, thickness, cv2.LINE_AA)
                        else:
                            # Show compact info during normal playback
                            info_text = f"Nearest: {nearest_face_name} | Dist: {min_distance:.2f}"
                            
                            # Get text size for background
                            font = cv2.FONT_HERSHEY_SIMPLEX
                            font_scale = 0.5
                            thickness = 1
                            (text_width, text_height), baseline = cv2.getTextSize(info_text, font, font_scale, thickness)
                            
                            # Draw semi-transparent background for text
                            bg_x1 = int(x)
                            bg_y1 = max(0, int(y - text_height - 8))
                            bg_x2 = int(x + text_width + 10)
                            bg_y2 = int(y)
                            
                            # Create overlay for semi-transparent background
                            overlay = detection_frame.copy()
                            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
                            cv2.addWeighted(overlay, 0.6, detection_frame, 0.4, 0, detection_frame)
                            
                            # Draw text in cyan color to match app theme
                            text_color = (255, 243, 0)  # BGR: Cyan neon
                            cv2.putText(detection_frame, info_text, (int(x + 5), info_y), 
                                       font, font_scale, text_color, thickness, cv2.LINE_AA)
                    except Exception as e:
                        print(f"Error drawing distance info: {e}")
                
                # Update metadata if requested
                if return_metadata:
                    metadata['faces_detected'] += 1
                    if name != "Unknown":
                        metadata['faces_recognized'] += 1
                    else:
                        metadata['faces_unknown'] += 1
                    
                    # Add face detection metadata
                    face_meta = {
                        'recognized_name': name,
                        'bbox': {'x': int(x), 'y': int(y), 'w': int(w_box), 'h': int(h_box)}
                    }
                    
                    if min_distance is not None and nearest_face_name is not None:
                        face_meta['nearest_match'] = nearest_face_name
                        face_meta['distance'] = float(min_distance)
                        if confidence is not None:
                            face_meta['confidence'] = float(confidence)
                        if distance_threshold is not None:
                            face_meta['distance_threshold'] = float(distance_threshold)
                            if confidence_threshold is not None:
                                face_meta['matched'] = bool(min_distance <= distance_threshold and (confidence is None or confidence >= confidence_threshold))
                            else:
                                face_meta['matched'] = bool(min_distance <= distance_threshold)
                    
                    metadata['detections'].append(face_meta)
            except Exception as e:
                print(f"Error processing face: {e}")
                continue
        
        # If searching for a specific person, only show frames where they're found
        if search_name:
            should_show = found_search_person
            if not found_search_person:
                # Show "Searching..." message
                try:
                    h, w = detection_frame.shape[:2]
                    text_x = max(10, w//2 - 200)
                    text_y = max(30, h//2)
                    cv2.putText(detection_frame, f"Searching for: {search_name}", 
                               (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)
                except Exception as e:
                    print(f"Error drawing search message: {e}")
    
    # Add config info to metadata
    if return_metadata:
        config = get_config()
        metadata['config'] = {
            'distance_threshold': config.get('distance_threshold', 12.0),
            'confidence_threshold': config.get('confidence_threshold', 0.85),
            'detection_score_threshold': config.get('detection_score_threshold', 0.6),
            'min_face_size': config.get('min_face_size', 50)
        }
        return detection_frame, is_detected, name_detected, should_show, metadata
    
    return detection_frame, is_detected, name_detected, should_show


def process_frame_fast(frame, source_id: str = "default", search_name: Optional[str] = None):
    """
    Fast/lightweight frame processing with optimizations:
    - Frame skipping
    - Result caching  
    - Downscaling for large frames
    
    Returns: (processed_frame, is_detected, name_detected, should_show)
    """
    global _last_processed_frames
    
    if frame is None or frame.size == 0:
        return frame, False, None, True
    
    # Check if we should skip this frame
    if not should_process_frame(source_id):
        # Return last processed frame if available
        if source_id in _last_processed_frames:
            return _last_processed_frames[source_id], False, None, True
        return frame, False, None, True
    
    # Downscale if needed for faster processing
    optimized_frame, was_scaled = get_optimized_frame(frame, source_id)
    
    # Process the frame
    processed, detected, name, show = process_frame(optimized_frame, search_name)
    
    # If we scaled down, scale back up for display
    if was_scaled:
        h, w = frame.shape[:2]
        processed = cv2.resize(processed, (w, h), interpolation=cv2.INTER_LINEAR)
    
    # Cache the result
    _last_processed_frames[source_id] = processed
    
    return processed, detected, name, show


class VideoStreamProcessor:
    """Thread-safe video stream processor for web streaming"""
    
    def __init__(self, source=0):
        self.source = source
        self.stream = None
        self.frame = None
        self.stopped = False
        self.thread = None
        self.lock = threading.Lock()
        
    def start(self):
        """Start the video stream"""
        try:
            print(f"Attempting to open video source: {self.source}")
            self.stream = cv2.VideoCapture(self.source)
            
            if not self.stream.isOpened():
                error_msg = f"Cannot open video source: {self.source}"
                print(error_msg)
                raise IOError(error_msg)
            
            # Test if we can read a frame
            ret, test_frame = self.stream.read()
            if not ret:
                print(f"Warning: Opened source but cannot read frames: {self.source}")
                # Don't fail here, might work after thread starts
            
            self.thread = threading.Thread(target=self.update, args=())
            self.thread.daemon = True
            self.thread.start()
            print(f"Video stream started successfully for: {self.source}")
            return self
        except Exception as e:
            print(f"Error starting video stream: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def update(self):
        """Continuously read frames from the video source"""
        while not self.stopped:
            grabbed, frame = self.stream.read()
            if not grabbed:
                # If it's a video file, loop it
                if isinstance(self.source, str):
                    self.stream.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    self.stopped = True
                    break
            
            with self.lock:
                self.frame = frame.copy()
            
            time.sleep(0.033)  # ~30 FPS
    
    def read(self):
        """Get the latest frame"""
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()
    
    def stop(self):
        """Stop the video stream"""
        self.stopped = True
        if self.thread is not None:
            self.thread.join()
        if self.stream is not None:
            self.stream.release()


# Global video stream processor instance
video_processor = None


# Store multiple processors by source
video_processors = {}


def get_video_processor(source=0):
    """Get or create a video processor instance for a specific source"""
    # If source is a string (file path or URL), use it directly
    # If source is an int, use as camera index
    source_key = str(source)
    
    # Check if processor exists and is still valid
    if source_key in video_processors:
        processor = video_processors[source_key]
        if not processor.stopped:
            return processor
        else:
            # Remove stopped processor
            del video_processors[source_key]
    
    # Create new processor
    try:
        # Determine actual source
        if isinstance(source, str):
            # File path or URL - clean it first
            video_source = source
            # Remove query parameters if present
            if '?' in video_source:
                video_source = video_source.split('?')[0]
            # URL decode if needed
            import urllib.parse
            video_source = urllib.parse.unquote(video_source)
            print(f"Processing video file: {video_source}")
        elif isinstance(source, int):
            # Camera index
            video_source = source
            print(f"Processing camera: {video_source}")
        else:
            # Fallback
            if USE_CAMERA:
                video_source = 0
            else:
                sources = get_video_sources(VIDEO_DIR)
                video_source = sources[0] if sources else 0
        
        processor = VideoStreamProcessor(video_source)
        result = processor.start()
        if result is None:
            print(f"Failed to start processor for source: {video_source}")
            return None
        
        video_processors[source_key] = processor
        return processor
    except Exception as e:
        print(f"Error creating video processor: {e}")
        return None

