import cv2
import socket
import subprocess
import platform
import os
from typing import List, Dict, Optional
import threading
import time

def discover_local_cameras(max_cameras: int = 10) -> List[Dict]:
    """Discover available local cameras"""
    cameras = []
    
    # Suppress OpenCV warnings for missing cameras
    import warnings
    import os
    
    # Set OpenCV to suppress errors
    os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
    
    for i in range(max_cameras):
        try:
            # Use backend to avoid verbose errors
            cap = cv2.VideoCapture(i, cv2.CAP_ANY)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    cameras.append({
                        'id': i,
                        'name': f'Camera {i}',
                        'type': 'local',
                        'status': 'available'
                    })
                cap.release()
            else:
                # If camera doesn't open, stop checking further (usually cameras are sequential)
                # Only continue if we found at least one camera (might have gaps)
                if i > 0 and len(cameras) == 0:
                    # No cameras found yet, but we've checked a few, continue
                    pass
                elif i > 2 and len(cameras) > 0:
                    # Found cameras but now hitting gaps, likely done
                    break
        except Exception:
            # Silently skip cameras that fail
            continue
    
    return cameras


def discover_network_cameras(network_range: str = None) -> List[Dict]:
    """Discover network cameras (RTSP, HTTP streams, etc.)"""
    network_cameras = []
    
    # Common RTSP ports and patterns
    common_ports = [554, 8554, 8080]
    common_paths = ['/stream', '/video', '/live', '/h264']
    
    # If network_range provided, scan it
    # Otherwise, try common IP camera addresses
    if network_range:
        # Implement network scanning if needed
        pass
    
    # For now, return empty list - can be extended with actual network scanning
    # This would require nmap or similar tools
    return network_cameras


def test_camera_connection(source: str) -> bool:
    """Test if a camera source is accessible"""
    try:
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            return ret
        return False
    except:
        return False


def get_camera_info(source: str) -> Optional[Dict]:
    """Get information about a camera source"""
    try:
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            
            return {
                'width': width,
                'height': height,
                'fps': fps,
                'available': True
            }
        return None
    except:
        return None

