"""
Face Recognition Configuration
Tune these parameters to improve accuracy
"""
import os
import json

# Configuration file path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(project_root, 'config', 'recognition_config.json')

# Default configuration values (matching model/OpenCV DNN + YuNet + SFace.py)
DEFAULT_CONFIG = {
    # Face Detection Parameters
    "detection_score_threshold": 0.6,  # From YuNet model initialization (score_threshold=0.6)
    
    # Face Recognition Parameters
    "distance_threshold": 12.0,  # From model file: DISTANCE_THRESHOLD = 12
    "confidence_threshold": 0.85,  # Minimum confidence for recognition (0.0-1.0)
    
    # Quality Control
    "min_face_size": 50,  # Minimum face size in pixels (width or height)
    "max_face_size": 2000,  # Maximum face size in pixels
    "require_multiple_encodings": False,  # Require multiple encodings per person for better accuracy
    
    # Recognition Strategy
    "use_average_encoding": True,  # Average multiple encodings per person
    "top_k_matches": 3,  # Consider top K matches before deciding
    "use_confidence_weighting": True,  # Weight matches by confidence
    
    # Performance
    "nms_threshold": 0.4,  # Non-maximum suppression threshold for overlapping detections
    "max_faces_per_frame": 10,  # Maximum faces to process per frame
}

# Load configuration from file or use defaults
_config = None


def load_config():
    """Load configuration from file or return defaults"""
    global _config
    
    if _config is not None:
        return _config
    
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r') as f:
                _config = json.load(f)
            # Merge with defaults to ensure all keys exist
            for key, value in DEFAULT_CONFIG.items():
                if key not in _config:
                    _config[key] = value
            print(f"Loaded configuration from {CONFIG_FILE}")
        except Exception as e:
            print(f"Error loading config, using defaults: {e}")
            _config = DEFAULT_CONFIG.copy()
    else:
        _config = DEFAULT_CONFIG.copy()
        save_config()  # Save defaults to file
    
    return _config


def save_config():
    """Save current configuration to file"""
    global _config
    os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
    
    try:
        with open(CONFIG_FILE, 'w') as f:
            json.dump(_config, f, indent=4)
        print(f"Configuration saved to {CONFIG_FILE}")
        return True
    except Exception as e:
        print(f"Error saving config: {e}")
        return False


def get_config(key=None):
    """Get configuration value(s)"""
    config = load_config()
    if key:
        return config.get(key, DEFAULT_CONFIG.get(key))
    return config


def set_config(key, value):
    """Set a configuration value"""
    global _config
    config = load_config()
    config[key] = value
    _config = config
    save_config()
    return True


def update_config(updates: dict):
    """Update multiple configuration values"""
    global _config
    config = load_config()
    config.update(updates)
    _config = config
    save_config()
    return True


def reset_config():
    """Reset configuration to defaults"""
    global _config
    _config = DEFAULT_CONFIG.copy()
    save_config()
    return True


# Accuracy tuning recommendations
ACCURACY_PRESETS = {
    "high_precision": {
        "distance_threshold": 10.0,
        "confidence_threshold": 0.9,
        "detection_score_threshold": 0.7,
        "min_face_size": 80,
        "use_average_encoding": True,
    },
    "balanced": {
        "distance_threshold": 12.0,  # Matching model file default
        "confidence_threshold": 0.85,
        "detection_score_threshold": 0.6,  # Matching model file default
        "min_face_size": 50,
        "use_average_encoding": True,
    },
    "high_recall": {
        "distance_threshold": 14.0,
        "confidence_threshold": 0.75,
        "detection_score_threshold": 0.5,
        "min_face_size": 40,
        "use_average_encoding": False,
    }
}


def apply_preset(preset_name: str):
    """Apply a preset configuration"""
    if preset_name in ACCURACY_PRESETS:
        update_config(ACCURACY_PRESETS[preset_name])
        return True
    return False


