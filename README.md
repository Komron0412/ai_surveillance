# AI Surveillance & Attendance System

A comprehensive AI-powered platform for real-time video surveillance, face recognition, and automated attendance management.

## 🚀 Features

### Core Surveillance
- **Real-time Video Streaming**: Low-latency MJPEG streaming from multiple sources.
- **Face Recognition**: Advanced face detection (YuNet) and recognition (SFace) with 99%+ accuracy.
- **Multi-Camera Support**: Seamlessly switch between webcams, IP cameras, and video files.
- **Person Search**: Search for a specific person across all camera feeds in real-time.
- **Auto-Tracking**: Automatically focus streams on detected individuals.

### 📱 Mobile Integration
- **Mobile Camera Support**: Turn any smartphone into a surveillance camera.
- **Wireless Streaming**: Stream video from mobile devices directly to the server via WebSocket.
- **QR Code Pairing**: Easy connection process for mobile devices.

### 📋 Attendance System
- **Automated Attendance**: Mark attendance automatically using face recognition from class photos or live streams.
- **Class Management**: Create classes, sections, and manage lecture schedules.
- **Student Database**: Manage student profiles with their face encodings.
- **Excel Export**: Generate detailed Excel attendance reports with student photos.
- **Google Sheets Integration**: Sync attendance data directly to Google Sheets for real-time collaboration.
- **Timetable Generation**: Auto-generate semester timetables.

## 🛠️ Installation

1. **Clone the repository**
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Verify Model Files**
   Ensure the following models are present in `model/trained_model/`:
   - `face_detection_yunet_2023mar.onnx`
   - `face_recognition_sface_2021dec.onnx`

## 🚦 Running the Application

Start the server using Uvicorn:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Access the dashboard at: `http://localhost:8000`

## 📖 Usage Guide

### 1. Surveillance Dashboard
- **Live Feed**: Watch real-time streams. Use the dropdown to switch sources.
- **Search**: Enter a name in the "Search Person" box. The system will filter streams to show only those containing the target person.

### 2. Mobile Camera Setup
- Navigate to the **Mobile** tab.
- Scan the QR code with your phone or visit the displayed URL on your mobile device.
- Grant camera permissions to start streaming to the main server.

### 3. Attendance Management
- **Add Students**: Go to the **Students** tab, upload a photo, and enter details.
- **Take Attendance**:
    - **Class Photo**: Upload a group photo of the class. The system detects faces and marks attendance.
    - **Live Sheet**: Select a class/section and date to generate an attendance sheet.
- **Google Sheets**:
    - Setup your Service Account (see [Google Sheets Setup](./GOOGLE_SHEETS_SETUP.md)).
    - Paste the JSON credentials in the settings.
    - Click "Sync to Sheets" to push attendance data to the cloud.

## 📂 Project Structure

```
ai_surveliance_backend/
├── main.py                 # Application entry point
├── controller/             # API Route configurations
│   ├── video_controller.py      # Video streaming logic
│   ├── mobile_controller.py     # Mobile streaming & WebSocket
│   ├── attendance_controller.py # Attendance management
│   └── ...
├── service/                # Business logic
│   ├── video_stream_service.py  # Frame processing & recognition
│   └── face_service.py          # Face encoding utilities
├── database/               # Data access layer
├── model/                  # AI Models (ONNX)
├── attendance_data/        # Generated excels & metadata
├── static/                 # Frontend assets (HTML/JS)
└── uploads/                # User uploaded assets
```

## 🔌 API Endpoints

### Surveillance
- `GET /video_feed`: Main video stream.
- `GET /video_feed/{source_id}`: Stream specific camera.

### Mobile
- `WS /mobile/ws/{device_id}`: WebSocket for mobile video upstream.
- `GET /mobile/devices`: List connected mobile devices.

### Attendance
- `GET /attendance/students`: List all students.
- `POST /attendance/students`: Register a new student.
- `POST /attendance/excel/upload-class-photo`: Generate attendance from a photo.
- `POST /attendance/excel/generate-attendance-sheet`: Create attendance workbook.

## ⚙️ Configuration

- **Video Source**: Edit `model/get_video.py` to change default camera settings.
- **Google Credentials**: See [GOOGLE_SHEETS_SETUP.md](./GOOGLE_SHEETS_SETUP.md) for detailed API setup instructions.

---
*Built with FastAPI, OpenCV, and InsightFace.*
