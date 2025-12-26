from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from controller.video_controller import router as video_router
from controller.upload_controller import router as upload_router
from controller.mobile_controller import router as mobile_router
from controller.camera_controller import router as camera_router
from controller.config_controller import router as config_router
from controller.attendance_controller import router as attendance_router
import os

project_root = os.path.dirname(os.path.abspath(__file__))

# Ensure required directories exist (for Render/cloud deployment)
os.makedirs(os.path.join(project_root, "uploads"), exist_ok=True)
os.makedirs(os.path.join(project_root, "config"), exist_ok=True)
os.makedirs(os.path.join(project_root, "attendance_data", "students"), exist_ok=True)
os.makedirs(os.path.join(project_root, "attendance_data", "sessions"), exist_ok=True)

app = FastAPI(
    title="AI Surveillance Backend",
    description="AI-powered face detection and recognition system",
    version="1.0.0"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(video_router, tags=["video"])
app.include_router(upload_router, tags=["upload"])
app.include_router(mobile_router, tags=["mobile"])
app.include_router(camera_router, tags=["camera"])
app.include_router(config_router, tags=["config"])
app.include_router(attendance_router, tags=["attendance"])

# Serve static files (frontend)
static_dir = "static"
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Serve uploaded images
uploads_dir = os.path.join(project_root, "uploads")
if os.path.exists(uploads_dir):
    app.mount("/uploads", StaticFiles(directory=uploads_dir), name="uploads")


@app.get("/")
async def read_root():
    """Serve the intro/landing page"""
    intro_path = os.path.join("static", "intro.html")
    if os.path.exists(intro_path):
        return FileResponse(intro_path)
    # Fallback to main dashboard
    frontend_path = os.path.join("static", "index.html")
    if os.path.exists(frontend_path):
        return FileResponse(frontend_path)
    return {"message": "AI Surveillance Backend API", "endpoints": ["/video_feed", "/video_feed/{source_id}", "/upload/image", "/upload/video", "/search/{query}"]}


@app.get("/dashboard")
async def dashboard():
    """Serve the main dashboard page"""
    frontend_path = os.path.join("static", "index.html")
    if os.path.exists(frontend_path):
        return FileResponse(frontend_path)
    return {"error": "Dashboard not found"}


@app.get("/presentation")
async def presentation():
    """Serve the project presentation page"""
    presentation_path = os.path.join("static", "presentation.html")
    if os.path.exists(presentation_path):
        return FileResponse(presentation_path)
    return {"error": "Presentation not found"}


@app.get("/attendance-page")
async def attendance_page():
    """Serve the class attendance page"""
    attendance_path = os.path.join("static", "attendance.html")
    if os.path.exists(attendance_path):
        return FileResponse(attendance_path)
    return {"error": "Attendance page not found"}


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}


@app.get("/favicon.ico")
async def favicon():
    """Return empty response for favicon requests"""
    from fastapi.responses import Response
    return Response(content=b"", media_type="image/x-icon")

