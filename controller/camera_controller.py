from fastapi import APIRouter
from fastapi.responses import JSONResponse
from service.camera_service import discover_local_cameras, discover_network_cameras, test_camera_connection, get_camera_info
from database.db import get_video_uploads
import os

router = APIRouter()

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEOS_DIR = os.path.join(project_root, 'uploads', 'videos')


@router.get("/cameras/local")
async def get_local_cameras():
    """Get list of available local cameras"""
    try:
        cameras = discover_local_cameras()
        return JSONResponse(content={
            'success': True,
            'cameras': cameras,
            'count': len(cameras)
        })
    except Exception as e:
        return JSONResponse(content={
            'success': False,
            'error': str(e)
        }, status_code=500)


@router.get("/cameras/network")
async def get_network_cameras():
    """Get list of available network cameras"""
    try:
        cameras = discover_network_cameras()
        return JSONResponse(content={
            'success': True,
            'cameras': cameras,
            'count': len(cameras)
        })
    except Exception as e:
        return JSONResponse(content={
            'success': False,
            'error': str(e)
        }, status_code=500)


@router.get("/cameras/test/{source}")
async def test_camera(source: str):
    """Test camera connection"""
    try:
        # Try as integer first (local camera)
        try:
            source_int = int(source)
            is_available = test_camera_connection(source_int)
        except ValueError:
            # Try as string (URL, file path, etc.)
            is_available = test_camera_connection(source)
        
        if is_available:
            info = get_camera_info(source_int if source.isdigit() else source)
            return JSONResponse(content={
                'success': True,
                'available': True,
                'info': info
            })
        else:
            return JSONResponse(content={
                'success': True,
                'available': False
            })
    except Exception as e:
        return JSONResponse(content={
            'success': False,
            'error': str(e)
        }, status_code=500)


@router.get("/videos/uploaded")
async def get_uploaded_videos():
    """Get list of uploaded videos"""
    try:
        videos = get_video_uploads()
        
        # Also check files in videos directory
        video_files = []
        if os.path.exists(VIDEOS_DIR):
            for filename in os.listdir(VIDEOS_DIR):
                if filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    video_files.append({
                        'filename': filename,
                        'path': os.path.join(VIDEOS_DIR, filename),
                        'type': 'uploaded'
                    })
        
        return JSONResponse(content={
            'success': True,
            'videos': videos,
            'files': video_files,
            'count': len(videos) + len(video_files)
        })
    except Exception as e:
        return JSONResponse(content={
            'success': False,
            'error': str(e)
        }, status_code=500)

