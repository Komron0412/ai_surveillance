from fastapi import APIRouter, Query, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
import cv2
import time
import numpy as np
from typing import Optional
from service.video_stream_service import get_video_processor, process_frame, process_frame_fast, initialize_models
from model.get_video import get_video_sources, USE_CAMERA

router = APIRouter()

# Import mobile streams for search functionality
try:
    from controller.mobile_controller import mobile_streams, mobile_streams_lock, mobile_raw_frames, mobile_raw_frames_lock
    MOBILE_STREAMS_AVAILABLE = True
except ImportError:
    MOBILE_STREAMS_AVAILABLE = False
    mobile_streams = {}
    mobile_streams_lock = None
    mobile_raw_frames = {}
    mobile_raw_frames_lock = None

# Initialize models on startup
models_initialized = False


def init_models():
    """Initialize models if not already done"""
    global models_initialized
    if not models_initialized:
        models_initialized = initialize_models()


# Global pause state for each stream
_pause_states = {}
_last_paused_frames = {}

def generate_frames(source=0, search_name: Optional[str] = None, paused: bool = False):
    """Generator function to yield video frames as JPEG
    
    Args:
        source: Video source
        search_name: Optional person name to search for
        paused: If True, pause the stream and show diagnostics
    """
    init_models()
    
    # Create unique key for this stream
    stream_key = f"{source}_{search_name or 'none'}"
    
    processor = get_video_processor(source)
    if processor is None:
        print(f"Error: Could not create processor for source: {source}")
        # Yield an error frame
        error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(error_frame, f"Error: Cannot open source {source}", (50, 240),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        ret, buffer = cv2.imencode('.jpg', error_frame)
        if ret:
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        return
    
    # Wait a bit for the processor to start reading frames
    time.sleep(0.5)
    
    last_frame_time = 0
    frame_interval = 1.0 / 20  # 20 FPS max (reduced for efficiency)
    no_frame_count = 0
    max_no_frame = 50  # Reduced wait iterations
    is_paused = paused
    
    # JPEG encoding params (optimized for speed)
    jpeg_quality = 75  # Lower quality = faster encoding + smaller size
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    
    while True:
        # Check if stream should be paused
        if stream_key in _pause_states:
            is_paused = _pause_states[stream_key]
        
        if is_paused:
            # When paused, use the last frame and show diagnostics
            if stream_key in _last_paused_frames:
                frame = _last_paused_frames[stream_key]
            else:
                # Get current frame for first pause
                frame = processor.read()
                if frame is not None:
                    _last_paused_frames[stream_key] = frame.copy()
                else:
                    time.sleep(0.1)
                    continue
        else:
            current_time = time.time()
            if current_time - last_frame_time < frame_interval:
                time.sleep(0.005)  # Shorter sleep
                continue
            
            frame = processor.read()
            if frame is None:
                no_frame_count += 1
                if no_frame_count > max_no_frame:
                    # If we've waited too long, yield an error message
                    error_frame = np.zeros((360, 480, 3), dtype=np.uint8)  # Smaller error frame
                    cv2.putText(error_frame, f"No frames: {source}", (30, 180),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    ret, buffer = cv2.imencode('.jpg', error_frame, encode_params)
                    if ret:
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                    time.sleep(0.5)
                    continue
                time.sleep(0.05)
                continue
            
            no_frame_count = 0
            _last_paused_frames[stream_key] = frame
            last_frame_time = current_time
        
        # Process frame with FAST face detection/recognition
        if is_paused:
            # Full processing when paused for diagnostics
            processed_frame, detected, name, should_show = process_frame(frame, search_name, show_diagnostics=True)
        else:
            # Fast processing for streaming
            processed_frame, detected, name, should_show = process_frame_fast(
                frame, 
                source_id=str(source),
                search_name=search_name
            )
        
        # If searching and person not found, skip frame
        if search_name and not should_show and not is_paused:
            continue
        
        # Encode frame as JPEG (optimized quality)
        ret, buffer = cv2.imencode('.jpg', processed_frame, encode_params)
        if not ret:
            continue
        
        frame_bytes = buffer.tobytes()
        
        # Yield frame in MJPEG format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        # Small delay when paused to reduce CPU usage
        if is_paused:
            time.sleep(0.1)


def generate_multi_camera_frames(search_name: str):
    """Generator for multi-camera search - searches across local cameras AND mobile streams"""
    init_models()
    
    # Get all available local sources
    if USE_CAMERA:
        sources = [0, 1, 2]  # Try cameras 0, 1, 2
    else:
        sources = get_video_sources('videos')
        if not sources:
            sources = [0]  # Fallback to camera 0
    
    # Initialize processors for local sources
    processors = {}
    for src in sources:
        try:
            proc = get_video_processor(src)
            if proc:
                processors[src] = proc
        except:
            continue
    
    last_frame_time = {}
    frame_interval = 1.0 / 15  # 15 FPS for multi-camera
    
    print(f"🔍 Starting search for '{search_name}' across {len(processors)} cameras + mobile devices")
    
    while True:
        found_any = False
        
        # Search in local cameras
        for src, processor in processors.items():
            current_time = time.time()
            if src in last_frame_time:
                if current_time - last_frame_time[src] < frame_interval:
                    continue
            
            frame = processor.read()
            if frame is None:
                continue
            
            # Process frame
            processed_frame, detected, name, should_show = process_frame(frame, search_name)
            
            # Only show if person is found
            if should_show and detected and name and name.upper() == search_name.upper():
                found_any = True
                last_frame_time[src] = current_time
                
                # Add source label
                h, w = processed_frame.shape[:2]
                cv2.putText(processed_frame, f"Camera {src}", (10, 30),
                         cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 2)
                
                # Encode and yield
                ret, buffer = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        # Search in mobile streams (use raw frames for better accuracy)
        if MOBILE_STREAMS_AVAILABLE and mobile_raw_frames_lock:
            mobile_devices = []
            with mobile_raw_frames_lock:
                mobile_devices = list(mobile_raw_frames.keys())
            
            for device_id in mobile_devices:
                current_time = time.time()
                mobile_key = f"mobile_{device_id}"
                if mobile_key in last_frame_time:
                    if current_time - last_frame_time[mobile_key] < frame_interval:
                        continue
                
                # Get raw frame from mobile stream
                frame_data = None
                with mobile_raw_frames_lock:
                    if device_id in mobile_raw_frames and len(mobile_raw_frames[device_id]) > 0:
                        # Peek at latest frame without removing
                        frame_data = mobile_raw_frames[device_id][-1]
                
                if frame_data is None:
                    continue
                
                # Decode raw JPEG frame
                nparr = np.frombuffer(frame_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    continue
                
                # Process frame for search
                processed_frame, detected, name, should_show = process_frame(frame, search_name)
                
                # Only show if person is found
                if should_show and detected and name and name.upper() == search_name.upper():
                    found_any = True
                    last_frame_time[mobile_key] = current_time
                    
                    # Add source label
                    h, w = processed_frame.shape[:2]
                    cv2.putText(processed_frame, f"Mobile: {device_id[:12]}", (10, 30),
                             cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 2)
                    
                    # Encode and yield
                    ret, buffer = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ret:
                        frame_bytes = buffer.tobytes()
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        if not found_any:
            time.sleep(0.1)  # Small delay when no person found


def generate_grid_search_frames(search_name: str, grid_cols: int = 3):
    """Generator for grid view search - shows ALL sources with person highlighted (OPTIMIZED)"""
    init_models()
    
    # Get all available local sources
    if USE_CAMERA:
        sources = [0]  # Start with camera 0
    else:
        sources = get_video_sources('videos')
        if not sources:
            sources = [0]
    
    # Initialize processors for local sources
    processors = {}
    for src in sources:
        try:
            proc = get_video_processor(src)
            if proc:
                processors[src] = proc
        except:
            continue
    
    frame_interval = 1.0 / 12  # ~12 FPS for grid view (faster, still efficient)
    last_update = 0
    
    # Keep recent active sources so grid doesn't flicker when detections drop for a moment
    active_sources = {}  # key -> {"last_seen": float, "frame": np.ndarray}
    stickiness_seconds = 2.0  # keep source in grid this long after last detection
    
    # JPEG encoding params (optimized)
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, 70]
    
    print(f"🔍 Starting GRID search for '{search_name}' across {len(processors)} cameras + mobile devices")
    
    while True:
        current_time = time.time()
        if current_time - last_update < frame_interval:
            time.sleep(0.01)
            continue
        last_update = current_time
        
        # Update active sources with new detections
        # Get frames from local cameras/videos
        for src, processor in processors.items():
            frame = processor.read()
            if frame is None:
                continue
            
            # Process frame with FAST processing
            processed_frame, detected, name, should_show = process_frame_fast(
                frame, 
                source_id=f"grid_{src}",
                search_name=search_name
            )
            
            # Check if person is found
            person_found = detected and name and name.upper() == search_name.upper()
            
            if should_show and person_found:
                # Add source label and highlight
                h, w = processed_frame.shape[:2]
                label = f"Cam {src}" if isinstance(src, int) else f"{str(src)[:12]}"
                cv2.rectangle(processed_frame, (0, 0), (w-1, h-1), (0, 255, 0), 4)
                cv2.putText(processed_frame, f"[FOUND] {label}", (5, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                key = f"cam_{src}"
                active_sources[key] = {
                    "last_seen": current_time,
                    "frame": processed_frame
                }
        
        # Get frames from mobile streams
        if MOBILE_STREAMS_AVAILABLE and mobile_raw_frames_lock:
            mobile_devices = []
            with mobile_raw_frames_lock:
                mobile_devices = list(mobile_raw_frames.keys())
            
            for device_id in mobile_devices:
                frame_data = None
                with mobile_raw_frames_lock:
                    if device_id in mobile_raw_frames and len(mobile_raw_frames[device_id]) > 0:
                        frame_data = mobile_raw_frames[device_id][-1]
                
                if frame_data is None:
                    continue
                
                # Decode raw JPEG frame
                nparr = np.frombuffer(frame_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    continue
                
                # Process frame with FAST processing
                processed_frame, detected, name, should_show = process_frame_fast(
                    frame,
                    source_id=f"grid_mobile_{device_id}",
                    search_name=search_name
                )
                
                # Check if person is found
                person_found = detected and name and name.upper() == search_name.upper()
                
                if should_show and person_found:
                    # Add source label and highlight
                    h, w = processed_frame.shape[:2]
                    label = f"Mob:{device_id[:6]}"
                    cv2.rectangle(processed_frame, (0, 0), (w-1, h-1), (0, 255, 0), 4)
                    cv2.putText(processed_frame, f"[FOUND] {label}", (5, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    key = f"mob_{device_id}"
                    active_sources[key] = {
                        "last_seen": current_time,
                        "frame": processed_frame
                    }
        
        # Build list of frames to show from active sources (with stickiness)
        frames_to_show = []
        for key, info in list(active_sources.items()):
            if current_time - info["last_seen"] <= stickiness_seconds:
                frames_to_show.append(info["frame"])
            else:
                # Drop stale sources
                active_sources.pop(key, None)
        
        if not frames_to_show:
            # No sources where the person is recently found - show placeholder
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder, f"'{search_name}' not found in any active source", (40, 240),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
            ret, buffer = cv2.imencode('.jpg', placeholder, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.5)
            continue
        
        # Calculate grid dimensions (fixed max 3 columns)
        num_frames = len(frames_to_show)
        grid_cols = min(3, num_frames)  # 3 sources per row when possible
        grid_rows = (num_frames + grid_cols - 1) // grid_cols
        
        # Resize all frames to smaller size for compact grid
        target_w, target_h = 280, 210  # Slightly smaller tiles for better fit
        resized_frames = []
        for frame in frames_to_show:
            resized = cv2.resize(frame, (target_w, target_h))
            resized_frames.append(resized)
        
        # Create grid
        grid_h = grid_rows * target_h
        grid_w = grid_cols * target_w
        grid_frame = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
        
        for i, frame in enumerate(resized_frames):
            row = i // grid_cols
            col = i % grid_cols
            y_start = row * target_h
            x_start = col * target_w
            grid_frame[y_start:y_start+target_h, x_start:x_start+target_w] = frame
        
        # Add search info at top
        info_bar = np.zeros((30, grid_w, 3), dtype=np.uint8)
        found_count = num_frames
        info_text = f"Searching: '{search_name}' | Active sources with match: {found_count}"
        cv2.putText(info_bar, info_text, (10, 22),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        
        # Combine info bar and grid
        final_frame = np.vstack([info_bar, grid_frame])
        
        # Encode and yield (using optimized params)
        ret, buffer = cv2.imencode('.jpg', final_frame, encode_params)
        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


@router.get("/video_feed/search/grid/{search_name}")
async def video_feed_search_grid(search_name: str, cols: int = Query(3, ge=1, le=6)):
    """Search for a person across all sources and display as grid"""
    return StreamingResponse(
        generate_grid_search_frames(search_name, cols),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@router.get("/video_feed")
async def video_feed(
    source: Optional[str] = Query(None), 
    search: Optional[str] = Query(None),
    paused: bool = Query(False)
):
    """Stream processed video with face detection/recognition
    
    Args:
        source: Video source (camera index as int, or file path as string)
        search: Optional person name to search for
        paused: If True, pause the stream and show diagnostics
    """
    # Clean source - remove query parameters if it's a file path
    clean_source = source
    if source and '?' in source:
        # Split on ? to remove query parameters
        clean_source = source.split('?')[0]
    
    # Try to parse as integer (camera index)
    try:
        source_int = int(clean_source) if clean_source else 0
        return StreamingResponse(
            generate_frames(source_int, search, paused),
            media_type="multipart/x-mixed-replace; boundary=frame"
        )
    except (ValueError, TypeError):
        # If not an integer, treat as file path or URL
        return StreamingResponse(
            generate_frames(clean_source, search, paused),
            media_type="multipart/x-mixed-replace; boundary=frame"
        )


@router.post("/video_feed/pause")
async def pause_stream(
    source: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    paused: bool = Query(True)
):
    """Pause or resume a video stream"""
    stream_key = f"{source or '0'}_{search or 'none'}"
    _pause_states[stream_key] = paused
    return JSONResponse(content={
        'success': True,
        'paused': paused,
        'stream_key': stream_key
    })


@router.get("/video_feed/metadata")
async def get_frame_metadata(
    source: Optional[str] = Query(default="0", description="Video source (camera index or file path)"),
    search: Optional[str] = Query(default=None, description="Optional search name")
):
    """Get model metadata for the current frame from a video source"""
    try:
        init_models()
        
        # Clean source - ensure it's a string and remove query parameters if present
        clean_source = str(source) if source else "0"
        if clean_source == "":
            clean_source = "0"  # Default to camera 0
        
        # Remove query parameters if present
        if '?' in clean_source:
            clean_source = clean_source.split('?')[0]
        
        # Get processor - try as integer first, then as string
        processor = None
        try:
            source_int = int(clean_source)
            processor = get_video_processor(source_int)
        except (ValueError, TypeError):
            # If not an integer, treat as file path or URL
            processor = get_video_processor(str(clean_source))
        
        if processor is None:
            raise HTTPException(status_code=404, detail=f"Cannot open source: {clean_source}")
        
        # Read current frame - wait a bit for processor to initialize
        import time
        time.sleep(0.2)  # Give processor time to start
        
        frame = None
        for _ in range(10):  # Try up to 10 times
            frame = processor.read()
            if frame is not None:
                break
            time.sleep(0.1)
        
        if frame is None:
            raise HTTPException(status_code=404, detail="No frame available from source")
        
        # Process frame with metadata
        try:
            result = process_frame(frame, search, return_metadata=True)
            if len(result) == 5:
                processed_frame, detected, name, should_show, metadata = result
            else:
                # Fallback if metadata not returned
                processed_frame, detected, name, should_show = result
                metadata = {'faces_detected': 0, 'faces_recognized': 0, 'faces_unknown': 0, 'detections': []}
        except Exception as e:
            print(f"Error processing frame: {e}")
            import traceback
            traceback.print_exc()
            # Return empty metadata on error
            metadata = {'faces_detected': 0, 'faces_recognized': 0, 'faces_unknown': 0, 'detections': [], 'error': str(e)}
            processed_frame = frame
            detected = False
            name = None
            should_show = True
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_to_native(obj):
            """Recursively convert numpy types to native Python types"""
            import numpy as np
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_to_native(value) for key, value in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_native(item) for item in obj]
            else:
                return obj
        
        # Convert metadata to JSON-serializable format
        serializable_metadata = convert_to_native(metadata)
        
        return JSONResponse(content={
            'success': True,
            'metadata': serializable_metadata,
            'detected': bool(detected) if detected is not None else False,
            'name': str(name) if name else None,
            'should_show': bool(should_show) if should_show is not None else True
        })
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error getting metadata: {str(e)}")


@router.get("/video_feed/{source_id}")
async def video_feed_by_id(
    source_id: int, 
    search: Optional[str] = Query(None),
    paused: bool = Query(False)
):
    """Stream processed video by source ID with optional search filter"""
    return StreamingResponse(
        generate_frames(source_id, search, paused),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@router.get("/video_feed/search/{search_name}")
async def video_feed_search(search_name: str):
    """Search for a person across all cameras and stream only where found"""
    return StreamingResponse(
        generate_multi_camera_frames(search_name),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

