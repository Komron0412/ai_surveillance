from fastapi import APIRouter, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, FileResponse
import cv2
import numpy as np
import asyncio
import threading
from collections import deque
from typing import Dict
import time
import os
import json
import base64

router = APIRouter()

# Store mobile streams - key: device_id, value: frame buffer
mobile_streams: Dict[str, deque] = {}
mobile_streams_lock = threading.Lock()

# Store RAW mobile frames for attendance - key: device_id, value: raw frame buffer
mobile_raw_frames: Dict[str, deque] = {}
mobile_raw_frames_lock = threading.Lock()

# Store active WebSocket connections - key: device_id, value: WebSocket
mobile_websockets: Dict[str, WebSocket] = {}
websockets_lock = threading.Lock()

# Track last frame time for each device
last_mobile_frame_time: Dict[str, float] = {}


@router.get("/mobile")
async def mobile_page():
    """Serve mobile streaming page"""
    mobile_path = os.path.join("static", "mobile.html")
    if os.path.exists(mobile_path):
        return FileResponse(mobile_path)
    return {"error": "Mobile page not found"}


@router.websocket("/mobile/ws/{device_id}")
async def websocket_mobile_stream(websocket: WebSocket, device_id: str):
    """WebSocket endpoint for receiving video stream from mobile device"""
    await websocket.accept()
    
    print(f"Mobile device {device_id} connected via WebSocket")
    
    # Store WebSocket connection
    with websockets_lock:
        mobile_websockets[device_id] = websocket
    
    # Initialize models if needed
    models_initialized_for_mobile = False
    def init_mobile_models():
        nonlocal models_initialized_for_mobile
        if not models_initialized_for_mobile:
            from service.video_stream_service import initialize_models
            models_initialized_for_mobile = initialize_models()
    
    init_mobile_models()
    
    try:
        while True:
            # Receive frame data from WebSocket
            # Can receive as binary (JPEG bytes) or JSON with base64 encoded image
            try:
                data = await websocket.receive()
                
                # Check for disconnect message
                if data.get("type") == "websocket.disconnect":
                    print(f"Mobile device {device_id} sent disconnect")
                    break
                
                frame = None
                
                if "bytes" in data:
                    # Binary data - could be JPEG image or video chunk (WebM/MP4)
                    frame_data = data["bytes"]
                    
                    # Try to decode as JPEG first (most common)
                    nparr = np.frombuffer(frame_data, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    
                    # If JPEG decode failed, might be video chunk
                    # For video chunks, we'd need to extract frames using OpenCV VideoCapture
                    # For now, skip video chunks and wait for JPEG frames
                    if frame is None:
                        # Check if it's a video chunk (WebM/MP4 header)
                        if len(frame_data) > 4:
                            header = frame_data[:4]
                            # WebM: 0x1A 0x45 0xDF 0xA3, MP4: various boxes
                            if header[0] == 0x1A and header[1] == 0x45:
                                # WebM chunk - skip for now (would need proper video decoder)
                                print(f"Received WebM chunk ({len(frame_data)} bytes), skipping...")
                                continue
                        continue
                    
                elif "text" in data:
                    # JSON data with base64 encoded image
                    try:
                        json_data = json.loads(data["text"])
                        if "frame" in json_data:
                            # Base64 encoded image
                            image_data = base64.b64decode(json_data["frame"])
                            nparr = np.frombuffer(image_data, np.uint8)
                            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                        else:
                            # Handle other JSON messages (e.g., ping/pong)
                            if json_data.get("type") == "ping":
                                await websocket.send_json({"type": "pong"})
                            continue
                    except json.JSONDecodeError:
                        continue
                else:
                    continue
                
                if frame is not None and frame.size > 0:
                    # Store RAW frame for attendance system (lower quality for speed)
                    raw_frame_jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
                    with mobile_raw_frames_lock:
                        if device_id not in mobile_raw_frames:
                            mobile_raw_frames[device_id] = deque(maxlen=3)  # Keep only 3 raw frames
                            print(f"📱 Created raw frame buffer for {device_id}")
                        mobile_raw_frames[device_id].append(raw_frame_jpeg)
                    
                    # Process frame with fast face recognition
                    from service.video_stream_service import process_frame_fast
                    processed_frame, detected, name, should_show = process_frame_fast(
                        frame, 
                        source_id=f"mobile_{device_id}",
                        search_name=None
                    )
                    
                    # Store processed frame
                    with mobile_streams_lock:
                        if device_id not in mobile_streams:
                            mobile_streams[device_id] = deque(maxlen=1)
                        mobile_streams[device_id].append(processed_frame)
                        last_mobile_frame_time[device_id] = time.time()
                    
                    # Send lightweight acknowledgment (less data)
                    try:
                        await websocket.send_json({
                            "status": "ok",
                            "detected": bool(detected)
                        })
                    except:
                        pass  # Ignore send errors
                    
            except WebSocketDisconnect:
                print(f"Mobile device {device_id} disconnected (inner)")
                break
            except RuntimeError as e:
                # Handle "receive after disconnect" error
                if "disconnect" in str(e).lower():
                    print(f"Mobile device {device_id} already disconnected")
                    break
                print(f"Runtime error from {device_id}: {e}")
                break
            except Exception as e:
                print(f"Error processing frame from {device_id}: {e}")
                # Don't continue on all errors - check if it's a disconnect-related error
                if "disconnect" in str(e).lower() or "closed" in str(e).lower():
                    break
                continue
                
    except WebSocketDisconnect:
        print(f"Mobile device {device_id} disconnected from WebSocket")
    except Exception as e:
        print(f"WebSocket error for {device_id}: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup on disconnect
        with websockets_lock:
            if device_id in mobile_websockets:
                del mobile_websockets[device_id]
        with mobile_streams_lock:
            if device_id in mobile_streams:
                del mobile_streams[device_id]
            if device_id in last_mobile_frame_time:
                del last_mobile_frame_time[device_id]
        with mobile_raw_frames_lock:
            if device_id in mobile_raw_frames:
                del mobile_raw_frames[device_id]


@router.post("/mobile/stream/{device_id}")
async def receive_mobile_stream(device_id: str, file: UploadFile = File(...)):
    """Receive video stream from mobile device"""
    try:
        # Read frame data
        frame_data = await file.read()
        
        # Convert to numpy array
        nparr = np.frombuffer(frame_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is not None:
            # Process frame with face recognition
            from service.video_stream_service import process_frame
            processed_frame, detected, name, should_show = process_frame(frame, search_name=None, show_diagnostics=False)
            
            with mobile_streams_lock:
                if device_id not in mobile_streams:
                    mobile_streams[device_id] = deque(maxlen=1)  # Keep only latest frame
                mobile_streams[device_id].append(processed_frame)
            
            return {"status": "received", "device_id": device_id, "detected": bool(detected), "name": name}
        else:
            return {"status": "error", "message": "Invalid frame data"}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}


@router.post("/mobile/stream/{device_id}/frame")
async def receive_mobile_frame(device_id: str, file: UploadFile = File(...)):
    """Receive single frame from mobile device (alternative endpoint)"""
    return await receive_mobile_stream(device_id, file)


def generate_mobile_stream(device_id: str):
    """Generator for mobile device stream with face recognition"""
    while True:
        frame = None
        
        with mobile_streams_lock:
            if device_id in mobile_streams and len(mobile_streams[device_id]) > 0:
                frame = mobile_streams[device_id][0].copy()
        
        if frame is not None:
            # Frame is already processed with face recognition
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            # No frame available, send placeholder
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder, f"Waiting for stream: {device_id}", (50, 240),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            ret, buffer = cv2.imencode('.jpg', placeholder, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        time.sleep(0.033)  # ~30 FPS


@router.get("/mobile/stream/{device_id}")
async def get_mobile_stream(device_id: str):
    """Get video stream from mobile device"""
    return StreamingResponse(
        generate_mobile_stream(device_id),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@router.get("/mobile/devices")
async def get_mobile_devices():
    """Get list of connected mobile devices"""
    with mobile_streams_lock:
        devices = []
        for device_id, frame_buffer in mobile_streams.items():
            if len(frame_buffer) > 0:
                devices.append({
                    'device_id': device_id,
                    'status': 'active',
                    'last_update': time.time()
                })
        return {"devices": devices, "count": len(devices)}


@router.delete("/mobile/stream/{device_id}")
async def disconnect_mobile_device(device_id: str):
    """Disconnect a mobile device"""
    with mobile_streams_lock:
        if device_id in mobile_streams:
            del mobile_streams[device_id]
            return {"status": "disconnected", "device_id": device_id}
        return {"status": "not_found", "device_id": device_id}

