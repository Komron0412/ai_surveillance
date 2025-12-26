from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
import os
import shutil
from typing import Optional
from service.face_service import process_uploaded_image, reload_encodings
from database.db import add_video_upload, get_video_uploads, search_face_by_label, get_all_labels, delete_face_encoding, get_encoding_count, get_label_images

router = APIRouter()

# Upload directories
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(project_root, 'uploads')
IMAGES_DIR = os.path.join(UPLOAD_DIR, 'images')
VIDEOS_DIR = os.path.join(UPLOAD_DIR, 'videos')

# Create directories if they don't exist
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(VIDEOS_DIR, exist_ok=True)


@router.post("/upload/image")
async def upload_image(
    file: UploadFile = File(...),
    label: str = Form(...)
):
    """Upload an image with a label for face recognition"""
    try:
        # Validate file type
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Validate label
        if not label or not label.strip():
            raise HTTPException(status_code=400, detail="Label is required")
        
        label = label.strip()
        
        # Read file content
        contents = await file.read()
        
        # Generate filename
        file_extension = os.path.splitext(file.filename)[1] or '.jpg'
        safe_label = "".join(c for c in label if c.isalnum() or c in (' ', '-', '_')).strip()
        filename = f"{safe_label}{file_extension}"
        file_path = os.path.join(IMAGES_DIR, filename)
        
        # Process image and save encoding
        result = process_uploaded_image(contents, label, file_path)
        
        if not result['success']:
            raise HTTPException(status_code=400, detail=result.get('error', 'Failed to process image'))
        
        # Reload encodings in video service
        reload_encodings()
        
        return JSONResponse(content={
            'success': True,
            'message': result['message'],
            'label': result['label'],
            'image_path': file_path
        })
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading image: {str(e)}")


@router.post("/upload/video")
async def upload_video(file: UploadFile = File(...)):
    """Upload a video file"""
    try:
        # Validate file type
        if not file.content_type or not file.content_type.startswith('video/'):
            raise HTTPException(status_code=400, detail="File must be a video")
        
        # Generate filename
        filename = file.filename
        file_path = os.path.join(VIDEOS_DIR, filename)
        
        # Save file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Add to database
        video_id = add_video_upload(filename, file_path)
        
        if video_id == -1:
            raise HTTPException(status_code=500, detail="Failed to save video record")
        
        return JSONResponse(content={
            'success': True,
            'message': 'Video uploaded successfully',
            'video_id': video_id,
            'filename': filename,
            'file_path': file_path
        })
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading video: {str(e)}")


@router.get("/labels")
async def get_labels():
    """Get all labels from database with encoding counts"""
    try:
        labels = get_all_labels()
        labels_with_counts = []
        for label in labels:
            count = get_encoding_count(label)
            labels_with_counts.append({
                'label': label,
                'encoding_count': count
            })
        
        return JSONResponse(content={
            'success': True,
            'labels': labels_with_counts,
            'count': len(labels)
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting labels: {str(e)}")


@router.get("/search/{query}")
async def search_faces(query: str):
    """Search for faces by label name"""
    try:
        results = search_face_by_label(query)
        return JSONResponse(content={
            'success': True,
            'query': query,
            'results': results,
            'count': len(results)
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error searching faces: {str(e)}")


@router.delete("/label/{label}")
async def delete_label(label: str):
    """Delete a face encoding by label"""
    try:
        success = delete_face_encoding(label)
        if success:
            # Reload encodings
            reload_encodings()
            return JSONResponse(content={
                'success': True,
                'message': f'Label "{label}" deleted successfully'
            })
        else:
            raise HTTPException(status_code=404, detail=f'Label "{label}" not found')
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting label: {str(e)}")


@router.get("/videos")
async def get_videos():
    """Get all uploaded videos"""
    try:
        videos = get_video_uploads()
        return JSONResponse(content={
            'success': True,
            'videos': videos,
            'count': len(videos)
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting videos: {str(e)}")


@router.get("/label/{label}/images")
async def get_label_images_endpoint(label: str):
    """Get all images for a specific label"""
    try:
        images = get_label_images(label)
        return JSONResponse(content={
            'success': True,
            'label': label,
            'images': images,
            'count': len(images)
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting label images: {str(e)}")

