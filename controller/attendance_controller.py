"""
Attendance Controller - Handles class attendance with face recognition
"""
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
import os
import json
import base64
import io
from datetime import timedelta
import cv2
import numpy as np
from datetime import datetime
import asyncio
from typing import Dict, List, Optional
import uuid
from PIL import Image

router = APIRouter(prefix="/attendance")

# Storage paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATTENDANCE_DIR = os.path.join(PROJECT_ROOT, "attendance_data")
EXCEL_OUTPUT_DIR = os.path.join(ATTENDANCE_DIR, "excel_output")
STUDENTS_DIR = os.path.join(ATTENDANCE_DIR, "students")
SESSIONS_DIR = os.path.join(ATTENDANCE_DIR, "sessions")
CLASSES_FILE = os.path.join(ATTENDANCE_DIR, "classes.json")
ATTENDANCE_RECORDS_FILE = os.path.join(ATTENDANCE_DIR, "attendance_records.json")

# Ensure directories exist
os.makedirs(STUDENTS_DIR, exist_ok=True)
os.makedirs(SESSIONS_DIR, exist_ok=True)
os.makedirs(EXCEL_OUTPUT_DIR, exist_ok=True)

# In-memory storage for active sessions
active_sessions: Dict[str, dict] = {}

# Import face recognition service
FACE_RECOGNITION_AVAILABLE = False
face_app = None

try:
    from insightface.app import FaceAnalysis
    face_app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    face_app.prepare(ctx_id=0, det_size=(640, 640))
    FACE_RECOGNITION_AVAILABLE = True
    print("✅ Attendance: Face recognition model loaded successfully")
except Exception as e:
    print(f"⚠️ Attendance: Face recognition not available: {e}")
    FACE_RECOGNITION_AVAILABLE = False
    face_app = None


def get_students_file():
    """Get path to students database file"""
    return os.path.join(ATTENDANCE_DIR, "students.json")


def load_students() -> List[dict]:
    """Load all students from database"""
    students_file = get_students_file()
    if os.path.exists(students_file):
        with open(students_file, 'r') as f:
            return json.load(f)
    return []


def save_students(students: List[dict]):
    """Save students to database"""
    students_file = get_students_file()
    with open(students_file, 'w') as f:
        json.dump(students, f, indent=2)


def load_sessions() -> List[dict]:
    """Load all attendance sessions"""
    sessions_file = os.path.join(ATTENDANCE_DIR, "sessions.json")
    if os.path.exists(sessions_file):
        with open(sessions_file, 'r') as f:
            return json.load(f)
    return []


def save_sessions(sessions: List[dict]):
    """Save sessions to database"""
    sessions_file = os.path.join(ATTENDANCE_DIR, "sessions.json")
    with open(sessions_file, 'w') as f:
        json.dump(sessions, f, indent=2)


def load_classes() -> List[dict]:
    if os.path.exists(CLASSES_FILE):
        with open(CLASSES_FILE, 'r') as f:
            return json.load(f)
    return []


def save_classes(classes: List[dict]):
    with open(CLASSES_FILE, 'w') as f:
        json.dump(classes, f, indent=2)


def load_attendance_records() -> List[dict]:
    if os.path.exists(ATTENDANCE_RECORDS_FILE):
        with open(ATTENDANCE_RECORDS_FILE, 'r') as f:
            return json.load(f)
    return []


def save_attendance_records(records: List[dict]):
    with open(ATTENDANCE_RECORDS_FILE, 'w') as f:
        json.dump(records, f, indent=2)


def _delete_class_workbook(class_id: str):
    path = _class_workbook_path(class_id)
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception as e:
            print(f"⚠️ Could not delete workbook {path}: {e}")

def _class_workbook_path(class_id: str) -> str:
    return os.path.join(EXCEL_OUTPUT_DIR, f"attendance_{class_id}.xlsx")


def _ensure_master_workbook(class_id: str):
    """Create attendance workbook for the class if missing."""
    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment
    except ImportError:
        raise HTTPException(status_code=400, detail="openpyxl is required. Install with: pip install openpyxl pillow")

    path = _class_workbook_path(class_id)
    if os.path.exists(path):
        return

    wb = openpyxl.Workbook()
    ws_faces = wb.active
    ws_faces.title = "Faces"
    ws_faces["A1"] = "Image"
    ws_faces["B1"] = "Name"
    ws_faces["C1"] = "Student ID"
    for cell in ["A1", "B1", "C1"]:
        ws_faces[cell].font = Font(bold=True)
        ws_faces[cell].alignment = Alignment(horizontal="center")
    ws_faces.column_dimensions["A"].width = 18
    ws_faces.column_dimensions["B"].width = 26
    ws_faces.column_dimensions["C"].width = 20

    ws_att = wb.create_sheet("Attendance")
    ws_att["A1"] = "Student ID"
    ws_att["B1"] = "Name"
    ws_att["C1"] = "Status"
    for cell in ["A1", "B1", "C1"]:
        ws_att[cell].font = Font(bold=True)
        ws_att[cell].alignment = Alignment(horizontal="center")
    ws_att.column_dimensions["A"].width = 20
    ws_att.column_dimensions["B"].width = 26
    ws_att.column_dimensions["C"].width = 12

    wb.save(path)


def _append_student_to_master(name: str, student_id: str, image_path: Optional[str] = None, class_ids: Optional[List[str]] = None):
    """Append a student to attendance workbooks (Faces + Attendance) for given classes (or all existing)."""
    try:
        import openpyxl
        from openpyxl.drawing.image import Image as OpenpyxlImage
        from openpyxl.styles import Alignment
    except ImportError:
        raise HTTPException(status_code=400, detail="openpyxl is required. Install with: pip install openpyxl pillow")

    classes = load_classes()
    target_classes = [c for c in classes if (not class_ids or c["id"] in class_ids)]
    if not target_classes and class_ids:
        return  # nothing to update

    for cls in target_classes:
        wb_path = _class_workbook_path(cls["id"])
        _ensure_master_workbook(cls["id"])
        wb = openpyxl.load_workbook(wb_path)
        # Faces sheet (shared per class)
        ws_faces = wb["Faces"]
        ws_att = wb["Attendance"] if "Attendance" in wb.sheetnames else wb.create_sheet("Attendance")

        next_face_row = ws_faces.max_row + 1
        if image_path and os.path.exists(image_path):
            pil_img = Image.open(image_path).convert("RGB")
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            buf.seek(0)
            xls_img = OpenpyxlImage(buf)
            xls_img.width = 96
            xls_img.height = 96
            ws_faces.add_image(xls_img, f"A{next_face_row}")
            ws_faces.row_dimensions[next_face_row].height = 80
        ws_faces[f"B{next_face_row}"] = name
        ws_faces[f"C{next_face_row}"] = student_id
        ws_faces[f"B{next_face_row}"].alignment = Alignment(vertical="center")
        ws_faces[f"C{next_face_row}"].alignment = Alignment(vertical="center")

        next_att_row = ws_att.max_row + 1
        ws_att[f"A{next_att_row}"] = student_id
        ws_att[f"B{next_att_row}"] = name
        ws_att[f"C{next_att_row}"] = ""

        wb.save(wb_path)


def _sanitize_sheet_name(name: str) -> str:
    """Excel sheet names max 31 chars and cannot contain certain chars."""
    invalid = ['\\', '/', '*', '[', ']', ':', '?']
    cleaned = "".join(c for c in name if c not in invalid)
    if len(cleaned) > 31:
        cleaned = cleaned[:31]
    return cleaned or "Sheet"


def _get_section_sheet(wb, subject: str, section: str):
    """Get or create a sheet for subject/section."""
    base = subject.strip() or "Subject"
    sec = section.strip() or "General"
    sheet_name = _sanitize_sheet_name(f"{base} - {sec}")
    if sheet_name in wb.sheetnames:
        return wb[sheet_name]
    ws = wb.create_sheet(sheet_name)
    ws["A1"] = "Subject"
    ws["B1"] = base
    ws["A2"] = "Section"
    ws["B2"] = sec
    ws["A3"] = "Date"
    ws["B3"] = ""
    ws["A5"] = "Student ID"
    ws["B5"] = "Name"
    # Attendance columns start at C
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 28
    return ws


def _generate_attendance_sheet(class_id: str, subject: str, lecture: str, section: str, date_str: str) -> str:
    """
    Update the master attendance workbook for the semester:
    - Uses existing students list.
    - One sheet per subject/section; appends a new date/lecture column.
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    except ImportError:
        raise HTTPException(status_code=400, detail="openpyxl is required. Install with: pip install openpyxl pillow")

    _ensure_master_workbook(class_id)
    students = load_students()
    wb_path = _class_workbook_path(class_id)
    wb = openpyxl.load_workbook(wb_path)
    ws = _get_section_sheet(wb, subject, section)

    header_font = Font(bold=True)
    center = Alignment(horizontal="center", vertical="center")
    thin = Side(border_style="thin", color="000000")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Metadata rows (overwrite with latest context)
    ws["A1"] = "Subject"
    ws["B1"] = subject or ws["B1"].value or ""
    ws["A2"] = "Section"
    ws["B2"] = section or ws["B2"].value or ""
    ws["A3"] = "Date"
    ws["B3"] = date_str or datetime.utcnow().strftime("%Y-%m-%d")
    ws["A1"].font = ws["A2"].font = ws["A3"].font = header_font

    # Ensure base headers
    ws["A5"] = "Student ID"
    ws["B5"] = "Name"
    # Attendance columns start at column C; append a new one per lecture/date
    base_cols = ["A", "B"]
    for col in base_cols:
        cell = ws[f"{col}5"]
        cell.font = header_font
        cell.alignment = center
        cell.border = border
        cell.fill = PatternFill(start_color="E7E9EB", end_color="E7E9EB", fill_type="solid")

    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 28
    ws.row_dimensions[5].height = 22

    # Ensure student rows exist and are synced with DB
    start_row = 6
    ws_students = {ws[f"A{row}"].value: row for row in range(start_row, ws.max_row + 1) if ws[f"A{row}"].value}
    row_idx = start_row
    for student in students:
        sid = student.get("id", "")
        name = student.get("name", "")
        if sid in ws_students:
            row_idx = ws_students[sid]
        else:
            row_idx = ws.max_row + 1 if ws.max_row >= start_row else start_row
        ws[f"A{row_idx}"] = sid
        ws[f"B{row_idx}"] = name
        for col in ["A", "B"]:
            cell = ws[f"{col}{row_idx}"]
            cell.border = border
            cell.alignment = Alignment(vertical="center")

    # Add new attendance column
    next_col_idx = ws.max_column + 1 if ws.max_column >= 3 else 3
    col_letter = openpyxl.utils.get_column_letter(next_col_idx)
    label_parts = [date_str or datetime.utcnow().strftime("%Y-%m-%d")]
    if lecture:
        label_parts.append(lecture)
    if section:
        label_parts.append(section)
    ws[f"{col_letter}5"] = " / ".join(label_parts)
    header_cell = ws[f"{col_letter}5"]
    header_cell.font = header_font
    header_cell.alignment = center
    header_cell.border = border
    header_cell.fill = PatternFill(start_color="DDEBF7", end_color="DDEBF7", fill_type="solid")
    ws.column_dimensions[col_letter].width = 14

    # Initialize attendance cells empty
    for row in range(start_row, ws.max_row + 1):
        cell = ws[f"{col_letter}{row}"]
        cell.value = ""
        cell.border = border
        cell.alignment = Alignment(vertical="center", horizontal="center")

    wb.save(wb_path)
    return os.path.basename(wb_path), wb_path


def _ensure_date_columns(ws, dates: List[datetime], header_row: int = 5, start_col: int = 3):
    """Ensure date columns exist; add missing ones after current max column."""
    import openpyxl
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    header_font = Font(bold=True)
    center = Alignment(horizontal="center", vertical="center")
    thin = Side(border_style="thin", color="000000")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    existing_headers = {}
    for col_idx in range(start_col, ws.max_column + 1):
        cell = ws.cell(row=header_row, column=col_idx)
        if cell.value:
            existing_headers[str(cell.value)] = col_idx

    next_col_idx = ws.max_column + 1 if ws.max_column >= start_col else start_col
    created_cols = []
    for dt in dates:
        label = dt.strftime("%d/%m/%y")
        if label in existing_headers:
            continue
        col_letter = openpyxl.utils.get_column_letter(next_col_idx)
        ws[f"{col_letter}{header_row}"] = label
        hdr = ws[f"{col_letter}{header_row}"]
        hdr.font = header_font
        hdr.alignment = center
        hdr.border = border
        hdr.fill = PatternFill(start_color="DDEBF7", end_color="DDEBF7", fill_type="solid")
        ws.column_dimensions[col_letter].width = 14
        created_cols.append(col_letter)
        next_col_idx += 1

    # Initialize empty cells for new columns
    start_row = header_row + 1
    for col_letter in created_cols:
        for row in range(start_row, ws.max_row + 1):
            cell = ws[f"{col_letter}{row}"]
            cell.value = cell.value or ""
            cell.border = border
            cell.alignment = Alignment(vertical="center", horizontal="center")

    return created_cols


def _save_faces_workbook(face_images: List[np.ndarray], filename: str) -> str:
    """
    Create an Excel workbook with Faces and Attendance sheets.
    Faces: Image | Name | Student ID
    Attendance: Student ID | Name | Status
    """
    try:
        import openpyxl
        from openpyxl.drawing.image import Image as OpenpyxlImage
        from openpyxl.styles import Font, Alignment
    except ImportError:
        raise HTTPException(status_code=400, detail="openpyxl is required. Install with: pip install openpyxl pillow")

    wb = openpyxl.Workbook()

    # Faces sheet
    ws_faces = wb.active
    ws_faces.title = "Faces"
    ws_faces["A1"] = "Image"
    ws_faces["B1"] = "Name"
    ws_faces["C1"] = "Student ID"
    for cell in ["A1", "B1", "C1"]:
        ws_faces[cell].font = Font(bold=True)
        ws_faces[cell].alignment = Alignment(horizontal="center")
    ws_faces.column_dimensions["A"].width = 18  # roughly fits a 96px image
    ws_faces.column_dimensions["B"].width = 26
    ws_faces.column_dimensions["C"].width = 20

    for idx, img_bgr in enumerate(face_images, start=2):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        buf.seek(0)
        xls_img = OpenpyxlImage(buf)
        xls_img.width = 96
        xls_img.height = 96
        cell_ref = f"A{idx}"
        ws_faces.add_image(xls_img, cell_ref)
        ws_faces[f"B{idx}"] = ""
        ws_faces[f"C{idx}"] = ""
        ws_faces[f"B{idx}"].alignment = Alignment(vertical="center")
        ws_faces[f"C{idx}"].alignment = Alignment(vertical="center")
        # Set row height to match image (points). ~72 points ≈ 96px at 96 DPI; use 80 for padding.
        ws_faces.row_dimensions[idx].height = 100

    # Attendance sheet
    ws_att = wb.create_sheet("Attendance")
    ws_att["A1"] = "Student ID"
    ws_att["B1"] = "Name"
    ws_att["C1"] = "Status"
    for cell in ["A1", "B1", "C1"]:
        ws_att[cell].font = Font(bold=True)
        ws_att[cell].alignment = Alignment(horizontal="center")
    ws_att.column_dimensions["A"].width = 20
    ws_att.column_dimensions["B"].width = 26
    ws_att.column_dimensions["C"].width = 12

    output_path = os.path.join(EXCEL_OUTPUT_DIR, filename)
    wb.save(output_path)
    return output_path


@router.get("/model-status")
async def get_model_status():
    """Check if face recognition model is available"""
    return {
        "available": FACE_RECOGNITION_AVAILABLE,
        "model": "InsightFace buffalo_l" if FACE_RECOGNITION_AVAILABLE else None
    }


@router.get("/students")
async def get_all_students():
    """Get all registered students"""
    students = load_students()
    return {"students": students, "count": len(students)}


@router.post("/students")
async def add_student(
    name: str = Form(...),
    student_id: str = Form(None),
    image: UploadFile = File(...)
):
    """Add a new student with their face image"""
    try:
        # Generate student ID if not provided
        if not student_id:
            student_id = f"STU-{uuid.uuid4().hex[:8].upper()}"
        
        # Read and save image
        image_data = await image.read()
        image_filename = f"{student_id}_{name.replace(' ', '_')}.jpg"
        image_path = os.path.join(STUDENTS_DIR, image_filename)
        
        # Decode and validate image
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Save image
        cv2.imwrite(image_path, img)
        
        # Register face with recognition system
        face_registered = False
        if FACE_RECOGNITION_AVAILABLE and face_app:
            try:
                faces = face_app.get(img)
                if len(faces) > 0:
                    face_registered = True
                    print(f"✅ Face detected for {name}")
            except Exception as e:
                print(f"Face registration error: {e}")
        
        # Add to students database
        students = load_students()
        student = {
            "id": student_id,
            "name": name,
            "image": image_filename,
            "registered_at": datetime.now().isoformat(),
            "face_registered": face_registered
        }
        
        # Check for duplicate
        existing = next((s for s in students if s["id"] == student_id), None)
        if existing:
            # Update existing
            students = [s if s["id"] != student_id else student for s in students]
        else:
            students.append(student)
        
        save_students(students)
        # Append to master Excel
        try:
            _append_student_to_master(name, student_id, image_path=image_path)
        except Exception as e:
            print(f"⚠️ Could not append to master Excel: {e}")
        
        return {
            "success": True,
            "student": student,
            "message": f"Student {name} registered successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/students/{student_id}")
async def delete_student(student_id: str):
    """Delete a student"""
    students = load_students()
    student = next((s for s in students if s["id"] == student_id), None)
    
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    
    # Remove image file (if exists and filename is valid)
    image_filename = student.get("image")
    if image_filename:
        try:
            image_path = os.path.join(STUDENTS_DIR, image_filename)
            if os.path.exists(image_path):
                os.remove(image_path)
        except Exception as e:
            # Log but don't block deletion if file removal fails
            print(f"⚠️ Error deleting image file for student {student_id}: {e}")
    
    # Remove from database
    students = [s for s in students if s["id"] != student_id]
    save_students(students)
    
    return {"success": True, "message": f"Student {student['name']} deleted"}


@router.post("/excel/upload-class-photo")
async def generate_excel_from_class_photo(file: UploadFile = File(...)):
    """
    Detect faces from a class photo and generate an Excel workbook with:
    - Faces sheet (Image, Name, Student ID)
    - Attendance sheet (Student ID, Name, Status)
    Returns a download URL.
    """
    if not FACE_RECOGNITION_AVAILABLE or not face_app:
        raise HTTPException(status_code=400, detail="Face recognition model is not available on the server.")

    try:
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        faces = face_app.get(img)
        if not faces:
            raise HTTPException(status_code=400, detail="No faces detected in the image.")

        face_images = []
        for face in faces:
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox
            padding = 20
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(img.shape[1], x2 + padding)
            y2 = min(img.shape[0], y2 + padding)
            face_region = img[y1:y2, x1:x2]
            if face_region.size == 0:
                continue
            face_images.append(face_region)

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"faces_attendance_{timestamp}.xlsx"
        output_path = _save_faces_workbook(face_images, filename)

        download_url = f"/attendance/excel/download?filename={filename}"
        return {
            "success": True,
            "faces_detected": len(face_images),
            "file": filename,
            "download_url": download_url,
            "message": f"Detected {len(face_images)} faces and generated Excel workbook."
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating Excel: {e}")


@router.get("/excel/list")
async def list_excel_files():
    """List generated Excel files."""
    files = []
    for fname in sorted(os.listdir(EXCEL_OUTPUT_DIR)):
        if fname.lower().endswith((".xlsx", ".xls")):
            files.append(fname)
    return {"files": files}


@router.get("/classes")
async def list_classes():
    return {"classes": load_classes()}


@router.delete("/classes")
async def delete_all_classes():
    """Delete all classes, attendance records, and class workbooks."""
    try:
        classes = load_classes()
        for cls in classes:
            _delete_class_workbook(cls["id"])
        save_classes([])
        save_attendance_records([])
        return {"success": True, "message": "All classes and attendance records deleted"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting classes: {e}")


@router.delete("/classes/{class_id}")
async def delete_class(class_id: str):
    """Delete a single class, its workbook, and related attendance records."""
    try:
        classes = load_classes()
        classes = [c for c in classes if c["id"] != class_id]
        save_classes(classes)

        # Remove attendance records for this class
        records = load_attendance_records()
        records = [r for r in records if r.get("class_id") != class_id]
        save_attendance_records(records)

        # Delete workbook
        _delete_class_workbook(class_id)

        return {"success": True, "message": f"Class {class_id} deleted"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting class: {e}")


@router.get("/classes/{class_id}/sections")
async def list_sections(class_id: str):
    classes = load_classes()
    klass = next((c for c in classes if c["id"] == class_id), None)
    if not klass:
        raise HTTPException(status_code=404, detail="Class not found")
    return {"sections": klass.get("sections", [])}


@router.get("/classes/{class_id}/dates")
async def list_dates(class_id: str):
    classes = load_classes()
    klass = next((c for c in classes if c["id"] == class_id), None)
    if not klass:
        raise HTTPException(status_code=404, detail="Class not found")
    return {"dates": klass.get("lecture_dates", [])}


@router.get("/excel/download")
async def download_excel(filename: str):
    """Download a generated Excel file."""
    safe_path = os.path.join(EXCEL_OUTPUT_DIR, filename)
    if not os.path.abspath(safe_path).startswith(os.path.abspath(EXCEL_OUTPUT_DIR)):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not os.path.exists(safe_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(safe_path, filename=filename, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@router.post("/excel/generate-attendance-sheet")
async def generate_attendance_sheet(
    class_id: Optional[str] = Form(None),
    subject: Optional[str] = Form(None),
    lecture: str = Form(""),
    section: str = Form(""),
    date: str = Form("")
):
    """Generate an attendance sheet populated with current students."""
    try:
        resolved_subject = subject
        if class_id:
            classes = load_classes()
            klass = next((c for c in classes if c["id"] == class_id), None)
            if not klass:
                raise HTTPException(status_code=404, detail="Class not found")
            resolved_subject = klass["subject"]
            if not section and klass.get("sections"):
                section = klass["sections"][0]["name"]
        if not resolved_subject:
            raise HTTPException(status_code=400, detail="Subject is required")
        if not section:
            raise HTTPException(status_code=400, detail="Section is required")
        # Need class_id; if not provided, try to find from subject
        resolved_class_id = class_id
        if not resolved_class_id:
            match = next((c for c in load_classes() if c["subject"] == resolved_subject), None)
            if match:
                resolved_class_id = match["id"]
            else:
                raise HTTPException(status_code=400, detail="class_id is required for per-subject workbooks")

        filename, _ = _generate_attendance_sheet(resolved_class_id, resolved_subject, lecture, section, date)
        download_url = f"/attendance/excel/download?filename={filename}"
        return {
            "success": True,
            "filename": filename,
            "download_url": download_url,
            "message": "Attendance sheet generated."
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating attendance sheet: {e}")


@router.post("/excel/create-timetable")
async def create_timetable(
    subject: str = Form(...),
    sections_count: int = Form(...),
    start_date: str = Form(...),
    end_date: str = Form(...),
    weekdays: str = Form("mon,tue,wed,thu,fri")  # comma-separated, e.g., "mon,fri"
):
    """
    Create/expand timetable for a subject with multiple sections:
    - Adds date columns for the range filtered by weekdays.
    - Syncs current students (no images needed).
    - Creates sections A, B, C... up to sections_count.
    """
    try:
        if not subject:
            raise HTTPException(status_code=400, detail="Subject is required")
        if sections_count <= 0:
            raise HTTPException(status_code=400, detail="sections_count must be > 0")
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        if end_dt < start_dt:
            raise HTTPException(status_code=400, detail="End date must be after start date")
        weekday_map = {
            "mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6
        }
        requested = {w.strip().lower() for w in weekdays.split(",") if w.strip()}
        requested_idx = {weekday_map[w] for w in requested if w in weekday_map}

        # Build date list
        dates = []
        curr = start_dt
        while curr <= end_dt:
            if curr.weekday() in requested_idx:
                dates.append(curr)
            curr += timedelta(days=1)

        # Persist class/timetable
        classes = load_classes()
        class_id = f"CLS-{uuid.uuid4().hex[:8].upper()}"
        sections = []
        for idx in range(sections_count):
            sections.append({
                "id": f"SEC-{uuid.uuid4().hex[:8].upper()}",
                "name": chr(ord('A') + idx) if idx < 26 else f"S{idx+1}"
            })

        new_class = {
            "id": class_id,
            "subject": subject,
            "sections": sections,
            "start_date": start_date,
            "end_date": end_date,
            "weekdays": list(requested),
            "lecture_dates": [d.strftime("%Y-%m-%d") for d in dates],
            "created_at": datetime.utcnow().isoformat()
        }
        classes.append(new_class)
        save_classes(classes)

        # Ensure sheets/columns in master workbook for each section
        students = load_students()
        import openpyxl
        from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
        wb_path = _class_workbook_path(class_id)
        _ensure_master_workbook(class_id)
        wb = openpyxl.load_workbook(wb_path)
        for sec in sections:
            ws = _get_section_sheet(wb, subject, sec["name"])
            header_font = Font(bold=True)
            center = Alignment(horizontal="center", vertical="center")
            thin = Side(border_style="thin", color="000000")
            border = Border(left=thin, right=thin, top=thin, bottom=thin)

            ws["A1"] = "Subject"
            ws["B1"] = subject or ws["B1"].value or ""
            ws["A2"] = "Section"
            ws["B2"] = sec["name"]
            ws["A3"] = "Date"
            ws["B3"] = ws["B3"].value or ""
            ws["A1"].font = ws["A2"].font = ws["A3"].font = header_font

            ws["A5"] = "Student ID"
            ws["B5"] = "Name"
            for col in ["A", "B"]:
                cell = ws[f"{col}5"]
                cell.font = header_font
                cell.alignment = center
                cell.border = border
                cell.fill = PatternFill(start_color="E7E9EB", end_color="E7E9EB", fill_type="solid")
            ws.column_dimensions["A"].width = 20
            ws.column_dimensions["B"].width = 28
            ws.row_dimensions[5].height = 22

            start_row = 6
            ws_students = {ws[f"A{row}"].value: row for row in range(start_row, ws.max_row + 1) if ws[f"A{row}"].value}
            for student in students:
                sid = student.get("id", "")
                name = student.get("name", "")
                if sid in ws_students:
                    row_idx = ws_students[sid]
                else:
                    row_idx = ws.max_row + 1 if ws.max_row >= start_row else start_row
                ws[f"A{row_idx}"] = sid
                ws[f"B{row_idx}"] = name
                for col in ["A", "B"]:
                    cell = ws[f"{col}{row_idx}"]
                    cell.border = border
                    cell.alignment = Alignment(vertical="center")

            date_objs = [datetime.strptime(d, "%Y-%m-%d") for d in new_class["lecture_dates"]]
            _ensure_date_columns(ws, date_objs, header_row=5, start_col=3)

        wb.save(wb_path)

        return {
            "success": True,
            "message": "Timetable created",
            "class_id": class_id,
            "sections": sections,
            "dates_added": [d.strftime("%Y-%m-%d") for d in dates]
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating timetable: {e}")


@router.post("/excel/mark-today")
async def mark_today_attendance(
    class_id: str = Form(...),
    section: str = Form(...),
    session_id: str = Form(...)
):
    """
    Mark detected students with '+' for the current date in the subject/section sheet.
    """
    try:
        classes = load_classes()
        klass = next((c for c in classes if c["id"] == class_id), None)
        if not klass:
            raise HTTPException(status_code=404, detail="Class not found")
        subject = klass["subject"]
        if not section:
            raise HTTPException(status_code=400, detail="Section is required")

        # Get session
        session = None
        if session_id in active_sessions:
            session = active_sessions[session_id]
        else:
            sessions = load_sessions()
            session = next((s for s in sessions if s["id"] == session_id), None)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        students = load_students()
        # Map student_id -> present flag
        attendance_map = {sid: data.get("present", False) for sid, data in session.get("attendance", {}).items()}

        import openpyxl
        from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

        _ensure_master_workbook(class_id)
        wb_path = _class_workbook_path(class_id)
        wb = openpyxl.load_workbook(wb_path)
        ws = _get_section_sheet(wb, subject, section)

        header_font = Font(bold=True)
        center = Alignment(horizontal="center", vertical="center")
        thin = Side(border_style="thin", color="000000")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)

        # Sync student rows
        start_row = 6
        ws_students = {ws[f"A{row}"].value: row for row in range(start_row, ws.max_row + 1) if ws[f"A{row}"].value}
        for student in students:
            sid = student.get("id", "")
            name = student.get("name", "")
            if sid in ws_students:
                row_idx = ws_students[sid]
            else:
                row_idx = ws.max_row + 1 if ws.max_row >= start_row else start_row
            ws[f"A{row_idx}"] = sid
            ws[f"B{row_idx}"] = name
            for col in ["A", "B"]:
                cell = ws[f"{col}{row_idx}"]
                cell.border = border
                cell.alignment = Alignment(vertical="center")

        # Ensure today's column exists
        today = datetime.utcnow()
        _ensure_date_columns(ws, [today], header_row=5, start_col=3)

        # Find today's column letter
        target_label = today.strftime("%d/%m/%y")
        target_col = None
        for col_idx in range(3, ws.max_column + 1):
            if str(ws.cell(row=5, column=col_idx).value) == target_label:
                target_col = openpyxl.utils.get_column_letter(col_idx)
                break
        if not target_col:
            raise HTTPException(status_code=500, detail="Could not find today's column after creation.")

        # Mark attendance
        for row in range(start_row, ws.max_row + 1):
            sid = ws[f"A{row}"].value
            if not sid:
                continue
            present = attendance_map.get(sid, False)
            cell = ws[f"{target_col}{row}"]
            cell.value = "+" if present else cell.value or ""
            cell.border = border
            cell.alignment = Alignment(vertical="center", horizontal="center")

        wb.save(wb_path)
        # Persist to attendance records
        records = load_attendance_records()
        records.append({
            "class_id": class_id,
            "section": section,
            "date": target_label,
            "marked_at": datetime.utcnow().isoformat(),
            "present_ids": [sid for sid, data in session.get("attendance", {}).items() if data.get("present", False)]
        })
        save_attendance_records(records)

        return {"success": True, "message": "Attendance marked for today", "date": target_label}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error marking attendance: {e}")


@router.post("/students/import-excel")
async def import_from_excel(file: UploadFile = File(...)):
    """Import students from Excel file (expects columns: Name, StudentID, Image)
    
    Column 1: Student Name
    Column 2: Student ID
    Column 3: Student Image (embedded image in Excel cell)
    """
    try:
        import io
        from PIL import Image
        
        # Try to import openpyxl for Excel reading
        try:
            import openpyxl
            from openpyxl.drawing.image import Image as OpenpyxlImage
        except ImportError:
            raise HTTPException(status_code=400, detail="openpyxl library is required for Excel import. Please install it: pip install openpyxl pillow")
        
        # Read Excel file - need to keep it in memory for image extraction
        content = await file.read()
        content_io = io.BytesIO(content)
        
        # Load workbook - need to keep archive open for image access
        wb = openpyxl.load_workbook(content_io, keep_links=True)
        ws = wb.active
        
        students = load_students()
        imported = 0
        images_imported = 0
        skipped_no_name = 0
        skipped_duplicate = 0
        
        # Get all images from the worksheet
        # Images are stored in ws._images (list of Image objects)
        image_map = {}  # Map row number to image data
        
        # Extract images and map them to rows
        print(f"🔍 Looking for images in worksheet...")
        try:
            # Access images from worksheet
            images = getattr(ws, '_images', [])
            print(f"📷 Found {len(images)} image(s) in worksheet")
            
            if not images:
                # Try accessing from workbook level
                if hasattr(wb, '_images'):
                    images = wb._images
                    print(f"📷 Found {len(images)} image(s) in workbook")
            
            # Also try accessing from drawing relationships
            if not images and hasattr(ws, '_rels'):
                print("🔍 Checking worksheet relationships for images...")
            
            for idx, img in enumerate(images):
                try:
                    print(f"🔍 Processing image {idx + 1}/{len(images)}...")
                    
                    # Get anchor (cell position)
                    anchor = None
                    if hasattr(img, 'anchor'):
                        anchor = img.anchor
                        print(f"  Anchor (method 1): {anchor}, type: {type(anchor)}")
                    elif hasattr(img, '_anchor'):
                        anchor = img._anchor
                        print(f"  Anchor (method 2): {anchor}, type: {type(anchor)}")
                    
                    if not anchor:
                        print(f"  ⚠️ No anchor found for image {idx + 1}")
                        continue
                    
                    from openpyxl.utils import coordinate_from_string, column_index_from_string
                    
                    # Parse anchor to get row and column
                    row_num = None
                    col_num = None
                    
                    if isinstance(anchor, str):
                        # Cell reference like 'C2'
                        col_letter, row_num = coordinate_from_string(anchor)
                        col_num = column_index_from_string(col_letter)
                        print(f"  Parsed anchor '{anchor}' -> Row: {row_num}, Col: {col_num}")
                    elif hasattr(anchor, 'row') and hasattr(anchor, 'col'):
                        # Anchor object with row/col attributes
                        row_num = anchor.row
                        col_num = anchor.col
                        print(f"  Anchor object -> Row: {row_num}, Col: {col_num}")
                    elif isinstance(anchor, tuple):
                        # Try to parse tuple
                        if len(anchor) >= 2:
                            try:
                                if isinstance(anchor[0], str):
                                    col_letter = anchor[0]
                                    row_num = int(anchor[1])
                                    col_num = column_index_from_string(col_letter)
                                else:
                                    row_num = int(anchor[0])
                                    col_num = int(anchor[1]) if isinstance(anchor[1], int) else column_index_from_string(str(anchor[1]))
                                print(f"  Parsed tuple {anchor} -> Row: {row_num}, Col: {col_num}")
                            except Exception as e:
                                print(f"  ⚠️ Error parsing tuple: {e}")
                                continue
                    
                    if not row_num or not col_num:
                        print(f"  ⚠️ Could not determine row/col for image {idx + 1}")
                        continue
                    
                    print(f"  Image at Row {row_num}, Col {col_num}")
                    
                    if col_num == 1:  # Column 1 (A) holds images
                        print(f"  ✅ Image is in column 1 (A), extracting data...")
                        # Get image data
                        image_data = None
                        
                        # Method 1: Direct _data() method
                        if hasattr(img, '_data'):
                            try:
                                image_data = img._data()
                                print(f"  ✅ Got image data via _data() method, size: {len(image_data) if image_data else 0} bytes")
                            except Exception as e:
                                print(f"  ⚠️ _data() method failed: {e}")
                        
                        # Method 2: From workbook archive (Excel files are ZIP archives)
                        if not image_data and hasattr(img, 'ref') and img.ref:
                            try:
                                print(f"  Trying archive method, ref: {img.ref}")
                                # Reload content to access archive
                                content_io.seek(0)
                                import zipfile
                                with zipfile.ZipFile(content_io, 'r') as zip_ref:
                                    # Images are usually in xl/media/ folder
                                    image_path = f"xl/media/{img.ref}" if not img.ref.startswith('xl/') else img.ref
                                    if image_path in zip_ref.namelist():
                                        image_data = zip_ref.read(image_path)
                                        print(f"  ✅ Got image data from archive, size: {len(image_data)} bytes")
                                    else:
                                        # Try to find image file
                                        for name in zip_ref.namelist():
                                            if 'image' in name.lower() and name.endswith(('.png', '.jpg', '.jpeg')):
                                                print(f"  Found potential image: {name}")
                                        print(f"  ⚠️ Image path '{image_path}' not found in archive")
                            except Exception as e:
                                print(f"  ⚠️ Archive method failed: {e}")
                                import traceback
                                traceback.print_exc()
                        
                        # Method 3: Try ref attribute directly
                        if not image_data and hasattr(img, 'ref'):
                            try:
                                # Try to read from the original content
                                content_io.seek(0)
                                import zipfile
                                zip_file = zipfile.ZipFile(content_io, 'r')
                                # List all files
                                all_files = zip_file.namelist()
                                print(f"  Archive contains {len(all_files)} files")
                                # Look for image files
                                image_files = [f for f in all_files if 'media' in f.lower() and f.endswith(('.png', '.jpg', '.jpeg'))]
                                print(f"  Found {len(image_files)} image files in archive")
                                if image_files:
                                    # Try to match by index or use first available
                                    # This is a fallback - ideally we'd match by ref
                                    if len(image_files) > idx:
                                        image_data = zip_file.read(image_files[idx])
                                        print(f"  ✅ Got image data from archive file {image_files[idx]}, size: {len(image_data)} bytes")
                                zip_file.close()
                            except Exception as e:
                                print(f"  ⚠️ Ref method failed: {e}")
                        
                        if image_data:
                            # Ensure it's bytes
                            if isinstance(image_data, str):
                                image_data = image_data.encode('latin-1')
                            image_map[row_num] = image_data
                            print(f"  ✅ Successfully mapped image to row {row_num}")
                        else:
                            print(f"  ⚠️ Could not extract image data for row {row_num}")
                    else:
                        print(f"  ⚠️ Image is in column {col_num}, not column 1, skipping")
                            
                except Exception as e:
                    print(f"⚠️ Error processing image {idx + 1}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            print(f"📊 Image map created: {len(image_map)} images mapped to rows")
            
            # Fallback: If no images mapped, try extracting all images from archive and match sequentially
            if len(image_map) == 0:
                print("🔄 Trying fallback: Extract all images from archive...")
                try:
                    content_io.seek(0)
                    import zipfile
                    with zipfile.ZipFile(content_io, 'r') as zip_ref:
                        # Find all image files in xl/media/
                        image_files = [f for f in zip_ref.namelist() 
                                     if 'xl/media' in f.lower() and f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
                        image_files.sort()  # Sort for consistent ordering
                        print(f"  Found {len(image_files)} image files in archive")
                        
                        # Also check drawings XML to match images to cells
                        try:
                            # Read drawings XML to find image-cell relationships
                            drawings_xml = None
                            for name in zip_ref.namelist():
                                if 'xl/drawings/drawing' in name and name.endswith('.xml'):
                                    drawings_xml = zip_ref.read(name).decode('utf-8')
                                    print(f"  Found drawings XML: {name}")
                                    break
                            
                            # If we have drawings XML, try to parse it (simplified)
                            # In practice, Excel stores image positions in drawing XML
                            # For now, we'll match sequentially
                        except Exception as e:
                            print(f"  ⚠️ Could not parse drawings XML: {e}")
                        
                        # Match images to rows sequentially (assuming they're in order)
                        # This assumes images in column C are in the same order as data rows
                        for idx, img_file in enumerate(image_files, start=2):  # Start from row 2 (skip header)
                            try:
                                image_data = zip_ref.read(img_file)
                                if image_data and len(image_data) > 100:  # Ensure it's a real image (at least 100 bytes)
                                    image_map[idx] = image_data
                                    print(f"  ✅ Mapped image {img_file} ({len(image_data)} bytes) to row {idx}")
                            except Exception as e:
                                print(f"  ⚠️ Error reading {img_file}: {e}")
                except Exception as e:
                    print(f"⚠️ Fallback extraction failed: {e}")
                    import traceback
                    traceback.print_exc()
            
        except Exception as e:
            print(f"⚠️ Error accessing images from worksheet: {e}")
            import traceback
            traceback.print_exc()
            # Continue without images - students will be imported without photos
        
        # Iterate through rows (starting from row 2, skipping header)
        for row_idx, row in enumerate(ws.iter_rows(min_row=2, values_only=False), start=2):
            # Columns: 1 = Image, 2 = Name, 3 = Student ID
            name_cell = row[1] if len(row) > 1 else None
            id_cell = row[2] if len(row) > 2 else None
            
            if not name_cell or not name_cell.value:
                if row_idx in image_map:
                    print(f"⚠️ Row {row_idx}: Image found but no name in cell B{row_idx}, skipping row")
                skipped_no_name += 1
                continue  # Skip rows without name
            
            name = str(name_cell.value).strip()
            student_id = str(id_cell.value).strip() if id_cell and id_cell.value else f"STU-{uuid.uuid4().hex[:8].upper()}"
            
            # Check for duplicate
            if any(s["id"] == student_id for s in students):
                print(f"⚠️ Row {row_idx} ({name}): Duplicate student ID '{student_id}', skipping")
                skipped_duplicate += 1
                continue  # Skip duplicates
            
            print(f"📝 Processing row {row_idx}: {name} (ID: {student_id})")
            
            # Try to extract image from column 1 (index 0)
            image_filename = None
            face_registered = False
            
            # Check if there's an image for this row
            if row_idx in image_map:
                print(f"📷 Found image for row {row_idx} ({name})")
                try:
                    image_data = image_map[row_idx]
                    
                    # Convert to PIL Image
                    pil_image = Image.open(io.BytesIO(image_data))
                    
                    # Convert to RGB if necessary
                    if pil_image.mode != 'RGB':
                        pil_image = pil_image.convert('RGB')
                    
                    # Save image
                    image_filename = f"{student_id}_{name.replace(' ', '_')}.jpg"
                    image_path = os.path.join(STUDENTS_DIR, image_filename)
                    
                    # Save as JPEG
                    pil_image.save(image_path, 'JPEG', quality=95)
                    
                    # Convert to numpy array for face recognition
                    img_array = np.array(pil_image)
                    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    
                    # Register face if face recognition is available
                    if FACE_RECOGNITION_AVAILABLE and face_app:
                        try:
                            faces = face_app.get(img_bgr)
                            if len(faces) > 0:
                                face_registered = True
                                print(f"✅ Face detected for {name} (ID: {student_id})")
                            else:
                                print(f"⚠️ No face detected in image for {name} (ID: {student_id})")
                        except Exception as e:
                            print(f"⚠️ Face detection error for {name}: {e}")
                    
                    images_imported += 1
                    
                except Exception as e:
                    print(f"⚠️ Error extracting image for row {row_idx} ({name}): {e}")
                    import traceback
                    traceback.print_exc()
            
            # Create student record
            student = {
                "id": student_id,
                "name": name,
                "image": image_filename,
                "registered_at": datetime.now().isoformat(),
                "face_registered": face_registered
            }
            
            students.append(student)
            imported += 1
            # Append to master Excel
            try:
                image_path_to_use = os.path.join(STUDENTS_DIR, image_filename) if image_filename else None
                _append_student_to_master(name, student_id, image_path=image_path_to_use)
            except Exception as e:
                print(f"⚠️ Could not append to master Excel for {name}: {e}")
        
        save_students(students)
        
        message = f"Imported {imported} students"
        if images_imported > 0:
            message += f" with {images_imported} images"
        if images_imported < imported:
            message += f". {imported - images_imported} students need photos added manually"
        
        # Add skip statistics
        if skipped_no_name > 0 or skipped_duplicate > 0:
            skip_details = []
            if skipped_no_name > 0:
                skip_details.append(f"{skipped_no_name} rows without names")
            if skipped_duplicate > 0:
                skip_details.append(f"{skipped_duplicate} duplicate IDs")
            if skip_details:
                message += f". Skipped: {', '.join(skip_details)}"
        
        print(f"📊 Import Summary: {imported} imported, {images_imported} images, {skipped_no_name} skipped (no name), {skipped_duplicate} skipped (duplicate)")
        
        return {
            "success": True,
            "imported": imported,
            "images_imported": images_imported,
            "skipped_no_name": skipped_no_name,
            "skipped_duplicate": skipped_duplicate,
            "message": message
        }
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error importing Excel file: {str(e)}")


@router.post("/students/import-list")
async def import_student_list(file: UploadFile = File(...)):
    """
    Import students from a simple Excel/CSV:
    Column 1 = Name, Column 2 = Student ID
    No images required.
    """
    try:
        content = await file.read()
        import csv
        import io as pyio
        students = load_students()
        imported = 0
        skipped_duplicate = 0

        if file.filename.lower().endswith(".csv"):
            reader = csv.reader(pyio.StringIO(content.decode("utf-8")))
            rows = list(reader)
        else:
            try:
                import openpyxl
            except ImportError:
                raise HTTPException(status_code=400, detail="openpyxl is required for Excel import. Install with: pip install openpyxl")
            wb = openpyxl.load_workbook(pyio.BytesIO(content))
            ws = wb.active
            rows = []
            for row in ws.iter_rows(values_only=True):
                rows.append(row)

        for idx, row in enumerate(rows, start=1):
            if idx == 1:
                # allow header row if strings match
                continue
            name = str(row[0]).strip() if len(row) > 0 and row[0] else ""
            student_id = str(row[1]).strip() if len(row) > 1 and row[1] else ""
            if not name:
                continue
            if not student_id:
                student_id = f"STU-{uuid.uuid4().hex[:8].upper()}"
            if any(s["id"] == student_id for s in students):
                skipped_duplicate += 1
                continue
            student = {
                "id": student_id,
                "name": name,
                "image": None,
                "registered_at": datetime.now().isoformat(),
                "face_registered": False
            }
            students.append(student)
            imported += 1
            try:
                _append_student_to_master(name, student_id, image_path=None)
            except Exception as e:
                print(f"⚠️ Could not append to master Excel for {name}: {e}")

        save_students(students)
        return {"success": True, "imported": imported, "skipped_duplicate": skipped_duplicate}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error importing student list: {e}")


@router.post("/students/{student_id}/photo")
async def update_student_photo(student_id: str, image: UploadFile = File(...)):
    """Update/add photo for a student"""
    students = load_students()
    student = next((s for s in students if s["id"] == student_id), None)
    
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    
    try:
        # Read and save image
        image_data = await image.read()
        image_filename = f"{student_id}_{student['name'].replace(' ', '_')}.jpg"
        image_path = os.path.join(STUDENTS_DIR, image_filename)
        
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        cv2.imwrite(image_path, img)
        
        # Register face
        face_registered = False
        if FACE_RECOGNITION_AVAILABLE and face_app:
            try:
                faces = face_app.get(img)
                if len(faces) > 0:
                    face_registered = True
                    print(f"✅ Face detected for {student['name']}")
            except Exception as e:
                print(f"Face registration error: {e}")
        
        # Update student record
        student["image"] = image_filename
        student["face_registered"] = face_registered
        save_students(students)
        
        return {
            "success": True,
            "face_registered": face_registered,
            "message": "Photo updated successfully"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/students/{student_id}/image")
async def get_student_image(student_id: str):
    """Get student image"""
    from fastapi.responses import FileResponse
    
    students = load_students()
    student = next((s for s in students if s["id"] == student_id), None)
    
    if not student or not student.get("image"):
        raise HTTPException(status_code=404, detail="Student or image not found")
    
    image_path = os.path.join(STUDENTS_DIR, student["image"])
    if not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail="Image file not found")
    
    return FileResponse(image_path, media_type="image/jpeg")


@router.post("/sessions/start")
async def start_attendance_session(
    class_name: str = Form(...),
    date: str = Form(None)
):
    """Start a new attendance session"""
    session_id = f"SES-{uuid.uuid4().hex[:8].upper()}"
    session_date = date or datetime.now().strftime("%Y-%m-%d")
    
    students = load_students()
    
    session = {
        "id": session_id,
        "class_name": class_name,
        "date": session_date,
        "started_at": datetime.now().isoformat(),
        "ended_at": None,
        "status": "active",
        "attendance": {s["id"]: {"present": False, "detected_at": None} for s in students},
        "total_students": len(students),
        "present_count": 0
    }
    
    # Store in active sessions
    active_sessions[session_id] = session
    
    # Save to persistent storage
    sessions = load_sessions()
    sessions.append(session)
    save_sessions(sessions)
    
    return {"success": True, "session": session}


@router.post("/sessions/{session_id}/end")
async def end_attendance_session(session_id: str):
    """End an attendance session"""
    if session_id in active_sessions:
        session = active_sessions[session_id]
        session["ended_at"] = datetime.now().isoformat()
        session["status"] = "completed"
        
        # Update persistent storage
        sessions = load_sessions()
        for i, s in enumerate(sessions):
            if s["id"] == session_id:
                sessions[i] = session
                break
        save_sessions(sessions)
        
        del active_sessions[session_id]
        return {"success": True, "session": session}
    
    raise HTTPException(status_code=404, detail="Session not found")


@router.get("/sessions")
async def get_all_sessions():
    """Get all attendance sessions"""
    sessions = load_sessions()
    return {"sessions": sessions}


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Get a specific session"""
    if session_id in active_sessions:
        return {"session": active_sessions[session_id]}
    
    sessions = load_sessions()
    session = next((s for s in sessions if s["id"] == session_id), None)
    if session:
        return {"session": session}
    
    raise HTTPException(status_code=404, detail="Session not found")


@router.websocket("/ws/{session_id}")
async def attendance_websocket(websocket: WebSocket, session_id: str):
    """WebSocket for real-time attendance tracking"""
    await websocket.accept()
    
    if session_id not in active_sessions:
        await websocket.send_json({"error": "Session not found"})
        await websocket.close()
        return
    
    session = active_sessions[session_id]
    students = load_students()
    
    # Create student lookup
    student_lookup = {s["id"]: s for s in students}
    
    # Load face embeddings for all students
    student_embeddings = []
    if FACE_RECOGNITION_AVAILABLE and face_app:
        print(f"📚 Loading face embeddings for {len(students)} students...")
        for student in students:
            if student.get("image"):
                image_path = os.path.join(STUDENTS_DIR, student["image"])
                if os.path.exists(image_path):
                    try:
                        img = cv2.imread(image_path)
                        if img is not None:
                            faces = face_app.get(img)
                            if len(faces) > 0:
                                student_embeddings.append({
                                    "student_id": student["id"],
                                    "name": student["name"],
                                    "embedding": faces[0].embedding
                                })
                                print(f"  ✅ Loaded: {student['name']}")
                            else:
                                print(f"  ⚠️ No face found in image for: {student['name']}")
                    except Exception as e:
                        print(f"  ❌ Error loading face for {student['name']}: {e}")
        print(f"📊 Loaded {len(student_embeddings)} student embeddings")
    
    try:
        while True:
            try:
                # Receive frame from client
                data = await websocket.receive()
                
                if data.get("type") == "websocket.disconnect":
                    break
                
                if "bytes" in data:
                    frame_data = data["bytes"]
                elif "text" in data:
                    try:
                        json_data = json.loads(data["text"])
                        if "frame" in json_data:
                            frame_data = base64.b64decode(json_data["frame"])
                        else:
                            continue
                    except:
                        continue
                else:
                    continue
                
                # Decode frame
                nparr = np.frombuffer(frame_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    continue
                
                detected_students = []
                face_boxes = []
                
                # Process frame for face detection
                if FACE_RECOGNITION_AVAILABLE and face_app:
                    try:
                        faces = face_app.get(frame)
                        
                        for face in faces:
                            bbox = face.bbox.astype(int)
                            bbox_list = bbox.tolist()
                            
                            # If no student embeddings, just show detection
                            if not student_embeddings:
                                face_boxes.append({
                                    "bbox": bbox_list,
                                    "matched": False,
                                    "name": "No students registered"
                                })
                                continue
                            
                            face_embedding = face.embedding
                            
                            # Compare with all student embeddings
                            best_match = None
                            best_similarity = 0
                            
                            for student_emb in student_embeddings:
                                # Compute cosine similarity
                                similarity = np.dot(face_embedding, student_emb["embedding"]) / (
                                    np.linalg.norm(face_embedding) * np.linalg.norm(student_emb["embedding"])
                                )
                                
                                if similarity > best_similarity and similarity > 0.4:  # Threshold
                                    best_similarity = similarity
                                    best_match = student_emb
                            
                            if best_match:
                                student_id = best_match["student_id"]
                                matched_name = f"{best_match['name']} ({best_similarity:.0%})"
                                
                                # Mark attendance if not already marked
                                if student_id in session["attendance"] and not session["attendance"][student_id]["present"]:
                                    session["attendance"][student_id]["present"] = True
                                    session["attendance"][student_id]["detected_at"] = datetime.now().isoformat()
                                    session["attendance"][student_id]["confidence"] = float(best_similarity)
                                    session["present_count"] += 1
                                    
                                    detected_students.append({
                                        "student_id": student_id,
                                        "name": best_match["name"],
                                        "confidence": float(best_similarity),
                                        "newly_detected": True
                                    })
                                else:
                                    detected_students.append({
                                        "student_id": student_id,
                                        "name": best_match["name"],
                                        "confidence": float(best_similarity),
                                        "newly_detected": False
                                    })
                                
                                face_boxes.append({
                                    "bbox": bbox_list,
                                    "matched": True,
                                    "name": matched_name
                                })
                            else:
                                face_boxes.append({
                                    "bbox": bbox_list,
                                    "matched": False,
                                    "name": "Unknown"
                                })
                    
                    except Exception as e:
                        print(f"Face detection error: {e}")
                        import traceback
                        traceback.print_exc()
                
                # Send response with face boxes for overlay
                response = {
                    "type": "attendance_update",
                    "faces": face_boxes,
                    "detected": detected_students,
                    "session": {
                        "id": session["id"],
                        "present_count": session["present_count"],
                        "total_students": session["total_students"],
                        "attendance": session["attendance"]
                    },
                    "timestamp": datetime.now().isoformat()
                }
                
                await websocket.send_json(response)
                
                # Update persistent storage only when there are new detections (not every frame)
                if detected_students and any(d.get('newly_detected') for d in detected_students):
                    sessions = load_sessions()
                    for i, s in enumerate(sessions):
                        if s["id"] == session_id:
                            sessions[i] = session
                            break
                    save_sessions(sessions)
                
            except WebSocketDisconnect:
                print(f"WebSocket disconnected for session {session_id}")
                break
            except RuntimeError as e:
                if "disconnect" in str(e).lower():
                    print(f"Runtime disconnect for session {session_id}")
                    break
                print(f"Runtime error (continuing): {e}")
                # Don't break on other runtime errors, continue processing
            except Exception as e:
                print(f"WebSocket error (continuing): {e}")
                # Don't break on general errors, continue processing
                import traceback
                traceback.print_exc()
    
    finally:
        print(f"Attendance WebSocket closed for session {session_id}")
        # Save final state
        try:
            sessions = load_sessions()
            for i, s in enumerate(sessions):
                if s["id"] == session_id:
                    sessions[i] = session
                    break
            save_sessions(sessions)
        except:
            pass


@router.websocket("/ws-mobile/{session_id}/{device_id}")
async def attendance_mobile_websocket(websocket: WebSocket, session_id: str, device_id: str):
    """WebSocket for attendance using mobile device stream"""
    await websocket.accept()
    
    if session_id not in active_sessions:
        await websocket.send_json({"error": "Session not found"})
        await websocket.close()
        return
    
    session = active_sessions[session_id]
    students = load_students()
    
    # Load face embeddings for all students
    student_embeddings = []
    if FACE_RECOGNITION_AVAILABLE and face_app:
        print(f"📚 Loading face embeddings for mobile attendance...")
        for student in students:
            if student.get("image"):
                image_path = os.path.join(STUDENTS_DIR, student["image"])
                if os.path.exists(image_path):
                    try:
                        img = cv2.imread(image_path)
                        if img is not None:
                            faces = face_app.get(img)
                            if len(faces) > 0:
                                student_embeddings.append({
                                    "student_id": student["id"],
                                    "name": student["name"],
                                    "embedding": faces[0].embedding
                                })
                    except Exception as e:
                        print(f"Error loading face: {e}")
        print(f"📊 Loaded {len(student_embeddings)} embeddings for mobile attendance")
    
    # Import mobile controller to get raw frames
    try:
        from controller.mobile_controller import mobile_raw_frames, mobile_raw_frames_lock
    except ImportError:
        mobile_raw_frames = {}
        mobile_raw_frames_lock = None
    
    print(f"📱 Starting mobile attendance for device: {device_id}")
    print(f"📱 mobile_raw_frames available: {mobile_raw_frames is not None}, lock: {mobile_raw_frames_lock is not None}")
    
    frame_count = 0
    no_frame_count = 0
    
    try:
        while True:
            try:
                # Get raw frame from mobile device
                frame_data = None
                if mobile_raw_frames_lock:
                    with mobile_raw_frames_lock:
                        available_devices = list(mobile_raw_frames.keys())
                        if no_frame_count % 50 == 0:  # Log every 50 iterations with no frames
                            print(f"📱 Available devices in raw_frames: {available_devices}, looking for: {device_id}")
                        if device_id in mobile_raw_frames and mobile_raw_frames[device_id]:
                            frame_data = mobile_raw_frames[device_id].popleft()
                            frame_count += 1
                            if frame_count % 10 == 1:
                                print(f"📱 Got frame #{frame_count} from {device_id}")
                else:
                    # Fallback if lock not available
                    if device_id in mobile_raw_frames and mobile_raw_frames[device_id]:
                        frame_data = mobile_raw_frames[device_id].popleft()
                
                if frame_data is not None:
                    no_frame_count = 0
                    # Decode frame
                    nparr = np.frombuffer(frame_data, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    
                    if frame is not None:
                        detected_students = []
                        
                        # Process frame for face detection
                        if FACE_RECOGNITION_AVAILABLE and face_app:
                            try:
                                faces = face_app.get(frame)
                                
                                for face in faces:
                                    bbox = face.bbox.astype(int)
                                    
                                    if not student_embeddings:
                                        color = (255, 165, 0)
                                        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                                        cv2.putText(frame, "Face Detected", (bbox[0], bbox[1] - 10),
                                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                                        continue
                                    
                                    face_embedding = face.embedding
                                    best_match = None
                                    best_similarity = 0
                                    
                                    for student_emb in student_embeddings:
                                        similarity = np.dot(face_embedding, student_emb["embedding"]) / (
                                            np.linalg.norm(face_embedding) * np.linalg.norm(student_emb["embedding"])
                                        )
                                        if similarity > best_similarity and similarity > 0.4:
                                            best_similarity = similarity
                                            best_match = student_emb
                                    
                                    if best_match:
                                        student_id = best_match["student_id"]
                                        if student_id in session["attendance"] and not session["attendance"][student_id]["present"]:
                                            session["attendance"][student_id]["present"] = True
                                            session["attendance"][student_id]["detected_at"] = datetime.now().isoformat()
                                            session["attendance"][student_id]["confidence"] = float(best_similarity)
                                            session["present_count"] += 1
                                            detected_students.append({
                                                "student_id": student_id,
                                                "name": best_match["name"],
                                                "confidence": float(best_similarity),
                                                "newly_detected": True
                                            })
                                        else:
                                            detected_students.append({
                                                "student_id": student_id,
                                                "name": best_match["name"],
                                                "confidence": float(best_similarity),
                                                "newly_detected": False
                                            })
                                        color = (0, 255, 0)
                                        label = f"{best_match['name']} ({best_similarity:.0%})"
                                    else:
                                        color = (0, 0, 255)
                                        label = "Unknown"
                                    
                                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                                    cv2.putText(frame, label, (bbox[0], bbox[1] - 10),
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                            except Exception as e:
                                print(f"Face detection error: {e}")
                        
                        # Encode processed frame
                        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                        processed_frame = base64.b64encode(buffer).decode('utf-8')
                        
                        response = {
                            "type": "attendance_update",
                            "frame": processed_frame,
                            "detected": detected_students,
                            "session": {
                                "id": session["id"],
                                "present_count": session["present_count"],
                                "total_students": session["total_students"],
                                "attendance": session["attendance"]
                            },
                            "timestamp": datetime.now().isoformat()
                        }
                        
                        await websocket.send_json(response)
                
                # If no frame available, send status update
                else:
                    no_frame_count += 1
                    # Check if device is connected
                    device_connected = False
                    if mobile_raw_frames_lock:
                        with mobile_raw_frames_lock:
                            device_connected = device_id in mobile_raw_frames
                    else:
                        device_connected = device_id in mobile_raw_frames
                    
                    await websocket.send_json({
                        "type": "attendance_update",
                        "status": "waiting" if device_connected else "device_not_streaming",
                        "message": "Waiting for frames from mobile device..." if device_connected else f"Mobile device {device_id} not streaming",
                        "session": {
                            "id": session["id"],
                            "present_count": session["present_count"],
                            "total_students": session["total_students"],
                            "attendance": session["attendance"]
                        },
                        "timestamp": datetime.now().isoformat()
                    })
                
                # Small delay to prevent busy loop
                await asyncio.sleep(0.15)
                
            except WebSocketDisconnect:
                break
            except RuntimeError as e:
                if "disconnect" in str(e).lower():
                    break
                print(f"Mobile attendance runtime error: {e}")
            except Exception as e:
                print(f"Mobile attendance error: {e}")
                import traceback
                traceback.print_exc()
                await asyncio.sleep(0.5)
    
    finally:
        print(f"Mobile attendance WebSocket closed for session {session_id}, device {device_id}")


@router.get("/sessions/{session_id}/report")
async def get_attendance_report(session_id: str):
    """Get attendance report for a session"""
    sessions = load_sessions()
    session = next((s for s in sessions if s["id"] == session_id), None)
    
    if not session:
        if session_id in active_sessions:
            session = active_sessions[session_id]
        else:
            raise HTTPException(status_code=404, detail="Session not found")
    
    students = load_students()
    student_lookup = {s["id"]: s for s in students}
    
    report = {
        "session": {
            "id": session["id"],
            "class_name": session["class_name"],
            "date": session["date"],
            "started_at": session["started_at"],
            "ended_at": session.get("ended_at"),
            "status": session["status"]
        },
        "summary": {
            "total_students": session["total_students"],
            "present": session["present_count"],
            "absent": session["total_students"] - session["present_count"],
            "attendance_rate": round(session["present_count"] / max(session["total_students"], 1) * 100, 1)
        },
        "students": []
    }
    
    for student_id, attendance in session["attendance"].items():
        student = student_lookup.get(student_id, {"name": "Unknown", "id": student_id})
        report["students"].append({
            "id": student_id,
            "name": student["name"],
            "present": attendance["present"],
            "detected_at": attendance.get("detected_at"),
            "confidence": attendance.get("confidence")
        })
    
    # Sort: present students first, then by name
    report["students"].sort(key=lambda x: (not x["present"], x["name"]))
    
    return report


@router.delete("/students/clear-all")
async def clear_all_students():
    """Clear all students (use with caution)"""
    # Clear student images
    for filename in os.listdir(STUDENTS_DIR):
        filepath = os.path.join(STUDENTS_DIR, filename)
        if os.path.isfile(filepath):
            os.remove(filepath)
    
    # Clear database
    save_students([])
    
    return {"success": True, "message": "All students cleared"}


# Google Sheets-based attendance system
GOOGLE_SHEETS_DIR = os.path.join(ATTENDANCE_DIR, "google_sheets")
os.makedirs(GOOGLE_SHEETS_DIR, exist_ok=True)


@router.post("/google-sheets/upload-class-photo")
async def upload_class_photo(
    file: UploadFile = File(...),
    spreadsheet_id: str = Form(...),
    credentials_json: Optional[str] = Form(None),
    drive_folder_id: Optional[str] = Form(None)
):
    """Upload class photo, detect all faces, and insert them into Google Sheets"""
    try:
        from service.google_sheets_service import (
            get_google_sheets_service,
            insert_face_images_to_sheet
        )
        
        # Read uploaded image
        image_data = await file.read()
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Detect all faces in the class photo
        face_images = []
        if FACE_RECOGNITION_AVAILABLE and face_app:
            try:
                faces = face_app.get(img)
                print(f"📷 Detected {len(faces)} faces in class photo")
                
                for idx, face in enumerate(faces):
                    bbox = face.bbox.astype(int)
                    x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                    
                    # Extract face region (with padding)
                    padding = 20
                    x1 = max(0, x1 - padding)
                    y1 = max(0, y1 - padding)
                    x2 = min(img.shape[1], x2 + padding)
                    y2 = min(img.shape[0], y2 + padding)
                    
                    face_region = img[y1:y2, x1:x2]
                    
                    # Convert to JPEG bytes
                    _, buffer = cv2.imencode('.jpg', face_region, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    face_image_bytes = buffer.tobytes()
                    
                    face_images.append({
                        'image_bytes': face_image_bytes,
                        'bbox': bbox.tolist()
                    })
                    
            except Exception as e:
                import traceback
                traceback.print_exc()
                raise HTTPException(status_code=500, detail=f"Error detecting faces: {str(e)}")
        else:
            raise HTTPException(status_code=400, detail="Face recognition model not available")
        
        if not face_images:
            raise HTTPException(status_code=400, detail="No faces detected in the image")
        
        # Insert faces into Google Sheets
        service = get_google_sheets_service(credentials_json)
        inserted_count = insert_face_images_to_sheet(
            service,
            spreadsheet_id,
            face_images,
            credentials_json,
            start_row=7,
            drive_folder_id=drive_folder_id
        )
        
        return {
            "success": True,
            "faces_detected": len(face_images),
            "faces_inserted": inserted_count,
            "message": f"Detected {len(face_images)} faces and inserted {inserted_count} into Google Sheets"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing class photo: {str(e)}")


@router.post("/google-sheets/create-template")
async def create_google_sheet_template(credentials_json: Optional[str] = Form(None)):
    """Create a new Google Sheet template with Faces and Attendance sheets
    
    Args:
        credentials_json: JSON string of Google service account credentials or OAuth2 token
    """
    try:
        # Creation is disabled per request; users must provide an existing sheet ID.
        raise HTTPException(
            status_code=400,
            detail="Sheet creation disabled. Please use an existing Google Sheet ID (shared with the service account) with 'Faces' and 'Attendance' tabs."
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error creating Google Sheet: {str(e)}")


@router.post("/google-sheets/process-faces")
async def process_faces_sheet_google(
    spreadsheet_id: str = Form(...),
    credentials_json: Optional[str] = Form(None)
):
    """Process Faces sheet from Google Sheets: detect faces from image URLs and register students"""
    try:
        from service.google_sheets_service import (
            get_google_sheets_service,
            read_faces_sheet,
            download_image_from_url
        )
        
        service = get_google_sheets_service(credentials_json)
        sheet_data = read_faces_sheet(service, spreadsheet_id)
        
        students = load_students()
        processed_count = 0
        faces_detected = 0
        errors = []
        
        for idx, row_data in enumerate(sheet_data, start=7):  # Start from row 7
            name = row_data.get('name')
            student_id = row_data.get('student_id') or f"STU-{uuid.uuid4().hex[:8].upper()}"
            image_url = row_data.get('image_url')
            
            if not name:
                continue
            
            # Check for duplicate
            if any(s["id"] == student_id for s in students):
                errors.append(f"Row {idx}: Duplicate ID '{student_id}'")
                continue
            
            # Process image if URL provided
            image_filename = None
            face_registered = False
            
            if image_url:
                try:
                    # Download image from URL
                    image_data = download_image_from_url(image_url)
                    
                    if image_data:
                        # Convert to PIL Image
                        from PIL import Image as PILImage
                        pil_image = PILImage.open(io.BytesIO(image_data))
                        if pil_image.mode != 'RGB':
                            pil_image = pil_image.convert('RGB')
                        
                        # Save image
                        image_filename = f"{student_id}_{name.replace(' ', '_')}.jpg"
                        image_path = os.path.join(STUDENTS_DIR, image_filename)
                        pil_image.save(image_path, 'JPEG', quality=95)
                        
                        # Detect face
                        img_array = np.array(pil_image)
                        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                        
                        if FACE_RECOGNITION_AVAILABLE and face_app:
                            try:
                                faces = face_app.get(img_bgr)
                                if len(faces) > 0:
                                    face_registered = True
                                    faces_detected += 1
                                    print(f"✅ Face detected for {name} (ID: {student_id})")
                                else:
                                    errors.append(f"Row {idx} ({name}): No face detected in image")
                            except Exception as e:
                                errors.append(f"Row {idx} ({name}): Face detection error: {str(e)}")
                    else:
                        errors.append(f"Row {idx} ({name}): Could not download image from URL")
                        
                except Exception as e:
                    errors.append(f"Row {idx} ({name}): Image processing error: {str(e)}")
            
            # Create student record
            student = {
                "id": student_id,
                "name": name,
                "image": image_filename,
                "registered_at": datetime.now().isoformat(),
                "face_registered": face_registered
            }
            
            students.append(student)
            processed_count += 1
        
        save_students(students)
        
        return {
            "success": True,
            "processed": processed_count,
            "faces_detected": faces_detected,
            "errors": errors,
            "message": f"Processed {processed_count} students, {faces_detected} faces detected"
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing Faces sheet: {str(e)}")


@router.post("/google-sheets/copy-to-attendance")
async def copy_students_to_attendance(
    spreadsheet_id: str = Form(...),
    credentials_json: Optional[str] = Form(None)
):
    """Copy student IDs and names from Faces sheet to Attendance sheet"""
    try:
        from service.google_sheets_service import (
            get_google_sheets_service,
            copy_students_to_attendance_sheet
        )
        
        service = get_google_sheets_service(credentials_json)
        copied_count = copy_students_to_attendance_sheet(service, spreadsheet_id)
        
        return {
            "success": True,
            "copied": copied_count,
            "message": f"Copied {copied_count} students to Attendance sheet"
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error copying students: {str(e)}")


@router.post("/google-sheets/update-attendance")
async def update_attendance_google_sheets(
    spreadsheet_id: str = Form(...),
    session_id: str = Form(...),
    credentials_json: Optional[str] = Form(None),
    class_name: str = Form(None),
    section: str = Form(None),
    mark_type: str = Form("+")  # "+" or "1"
):
    """Update Attendance sheet in Google Sheets with detected students (mark with + or 1)"""
    try:
        from service.google_sheets_service import (
            get_google_sheets_service,
            update_attendance_sheet
        )
        
        # Get session data
        session = None
        if session_id in active_sessions:
            session = active_sessions[session_id]
        else:
            sessions = load_sessions()
            session = next((s for s in sessions if s["id"] == session_id), None)
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Get all students
        students = load_students()
        
        # Build attendance data dictionary
        attendance_data = {}
        for student_id, attendance in session["attendance"].items():
            attendance_data[student_id] = attendance.get("present", False)
        
        # Get Google Sheets service
        service = get_google_sheets_service(credentials_json)
        
        # Update attendance sheet with custom mark type
        update_attendance_sheet(
            service,
            spreadsheet_id,
            students,
            attendance_data,
            class_name or session.get("class_name", ""),
            section or "",
            mark_type
        )
        
        spreadsheet_url = f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}"
        
        return {
            "success": True,
            "spreadsheet_url": spreadsheet_url,
            "message": f"Attendance sheet updated successfully (marked with '{mark_type}')"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error updating attendance sheet: {str(e)}")


# Keep Excel endpoints for backward compatibility (deprecated)
@router.get("/excel/template")
async def generate_excel_template():
    """Generate Excel template with Faces and Attendance sheets (DEPRECATED - Use Google Sheets)"""
    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
        from openpyxl.drawing.image import Image as OpenpyxlImage
        from openpyxl.utils import get_column_letter
        from fastapi.responses import FileResponse
        
        wb = openpyxl.Workbook()
        
        # Remove default sheet
        if 'Sheet' in wb.sheetnames:
            wb.remove(wb['Sheet'])
        
        # === FACES SHEET ===
        ws_faces = wb.create_sheet("Faces")
        
        # Headers
        ws_faces['A1'] = 'Face Image'
        ws_faces['B1'] = 'Student Name'
        ws_faces['C1'] = 'Student ID'
        
        # Style headers
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=12)
        border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        for col in ['A', 'B', 'C']:
            cell = ws_faces[f'{col}1']
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = border
        
        # Set column widths
        ws_faces.column_dimensions['A'].width = 20  # Image column
        ws_faces.column_dimensions['B'].width = 25  # Name column
        ws_faces.column_dimensions['C'].width = 20  # ID column
        
        # Set row height for image rows
        ws_faces.row_dimensions[1].height = 30
        
        # Instructions
        ws_faces['A2'] = 'Instructions:'
        ws_faces['A2'].font = Font(bold=True, italic=True)
        ws_faces.merge_cells('A2:C2')
        ws_faces['A3'] = '1. Insert student face images in column A (starting from row 2)'
        ws_faces.merge_cells('A3:C3')
        ws_faces['A4'] = '2. Write student name in column B'
        ws_faces.merge_cells('A4:C4')
        ws_faces['A5'] = '3. Write student ID in column C'
        ws_faces.merge_cells('A5:C5')
        ws_faces['A6'] = '4. Upload this file to process faces and register students'
        ws_faces.merge_cells('A6:C6')
        
        # === ATTENDANCE SHEET ===
        ws_attendance = wb.create_sheet("Attendance")
        
        # Title row (Class Name and Section)
        ws_attendance.merge_cells('A1:B1')
        ws_attendance['A1'] = 'Class Name:'
        ws_attendance['A1'].font = Font(bold=True, size=14)
        ws_attendance['C1'] = ''  # Will be filled by user
        
        ws_attendance.merge_cells('A2:B2')
        ws_attendance['A2'] = 'Section:'
        ws_attendance['A2'].font = Font(bold=True, size=14)
        ws_attendance['C2'] = ''  # Will be filled by user
        
        # Empty row
        ws_attendance['A3'] = ''
        
        # Student list headers
        ws_attendance['A4'] = 'Student ID'
        ws_attendance['B4'] = 'Student Name'
        ws_attendance['C4'] = 'Attendance'
        
        # Style attendance headers
        for col in ['A', 'B', 'C']:
            cell = ws_attendance[f'{col}4']
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = border
        
        # Set column widths
        ws_attendance.column_dimensions['A'].width = 20
        ws_attendance.column_dimensions['B'].width = 30
        ws_attendance.column_dimensions['C'].width = 15
        
        ws_attendance.row_dimensions[4].height = 30
        
        # Instructions
        ws_attendance['A5'] = 'Instructions:'
        ws_attendance['A5'].font = Font(bold=True, italic=True)
        ws_attendance.merge_cells('A5:C5')
        ws_attendance['A6'] = '1. Fill in Class Name and Section in row 1-2'
        ws_attendance.merge_cells('A6:C6')
        ws_attendance['A7'] = '2. Student list will be auto-populated from Faces sheet'
        ws_attendance.merge_cells('A7:C7')
        ws_attendance['A8'] = '3. System will mark "+" in Attendance column when student is detected'
        ws_attendance.merge_cells('A8:C8')
        
        # Save template
        template_path = os.path.join(EXCEL_OUTPUT_DIR, "attendance_template.xlsx")
        wb.save(template_path)
        
        return FileResponse(
            template_path,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename="attendance_template.xlsx"
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error generating template: {str(e)}")


@router.post("/excel/process-faces")
async def process_faces_sheet(file: UploadFile = File(...)):
    """Process Faces sheet: detect faces from images and populate student data"""
    try:
        import openpyxl
        from openpyxl.drawing.image import Image as OpenpyxlImage
        from PIL import Image
        import io
        import zipfile
        
        # Read Excel file
        content = await file.read()
        content_io = io.BytesIO(content)
        
        # Load workbook
        wb = openpyxl.load_workbook(content_io, keep_links=True)
        
        if 'Faces' not in wb.sheetnames:
            raise HTTPException(status_code=400, detail="Faces sheet not found in Excel file")
        
        ws_faces = wb['Faces']
        students = load_students()
        
        processed_count = 0
        faces_detected = 0
        errors = []
        
        # Extract images from Excel
        image_map = {}
        try:
            images = getattr(ws_faces, '_images', [])
            print(f"📷 Found {len(images)} image(s) in Faces sheet")
            
            for idx, img in enumerate(images):
                try:
                    # Get anchor (cell position)
                    anchor = None
                    if hasattr(img, 'anchor'):
                        anchor = img.anchor
                    elif hasattr(img, '_anchor'):
                        anchor = img._anchor
                    
                    if not anchor:
                        continue
                    
                    from openpyxl.utils import coordinate_from_string, column_index_from_string
                    
                    row_num = None
                    col_num = None
                    
                    if isinstance(anchor, str):
                        col_letter, row_num = coordinate_from_string(anchor)
                        col_num = column_index_from_string(col_letter)
                    elif hasattr(anchor, 'row') and hasattr(anchor, 'col'):
                        row_num = anchor.row
                        col_num = anchor.col
                    elif isinstance(anchor, tuple):
                        if len(anchor) >= 2:
                            if isinstance(anchor[0], str):
                                col_letter = anchor[0]
                                row_num = int(anchor[1])
                                col_num = column_index_from_string(col_letter)
                            else:
                                row_num = int(anchor[0])
                                col_num = int(anchor[1]) if isinstance(anchor[1], int) else column_index_from_string(str(anchor[1]))
                    
                    if row_num and col_num == 1:  # Column A
                        # Extract image data
                        image_data = None
                        
                        if hasattr(img, '_data'):
                            try:
                                image_data = img._data()
                            except:
                                pass
                        
                        if not image_data and hasattr(img, 'ref') and img.ref:
                            try:
                                content_io.seek(0)
                                with zipfile.ZipFile(content_io, 'r') as zip_ref:
                                    image_path = f"xl/media/{img.ref}" if not img.ref.startswith('xl/') else img.ref
                                    if image_path in zip_ref.namelist():
                                        image_data = zip_ref.read(image_path)
                            except:
                                pass
                        
                        if image_data:
                            image_map[row_num] = image_data
                            print(f"✅ Mapped image to row {row_num}")
                except Exception as e:
                    print(f"⚠️ Error processing image {idx + 1}: {e}")
                    continue
        except Exception as e:
            print(f"⚠️ Error extracting images: {e}")
        
        # Process rows starting from row 2 (skip header and instructions)
        start_row = 7  # After instructions
        for row_idx in range(start_row, ws_faces.max_row + 1):
            name_cell = ws_faces[f'B{row_idx}']
            id_cell = ws_faces[f'C{row_idx}']
            
            # Skip if no name
            if not name_cell.value:
                continue
            
            name = str(name_cell.value).strip()
            student_id = str(id_cell.value).strip() if id_cell.value else f"STU-{uuid.uuid4().hex[:8].upper()}"
            
            # Check for duplicate
            if any(s["id"] == student_id for s in students):
                errors.append(f"Row {row_idx}: Duplicate ID '{student_id}'")
                continue
            
            # Process image if available
            image_filename = None
            face_registered = False
            
            if row_idx in image_map:
                try:
                    image_data = image_map[row_idx]
                    
                    # Convert to PIL Image
                    pil_image = Image.open(io.BytesIO(image_data))
                    if pil_image.mode != 'RGB':
                        pil_image = pil_image.convert('RGB')
                    
                    # Save image
                    image_filename = f"{student_id}_{name.replace(' ', '_')}.jpg"
                    image_path = os.path.join(STUDENTS_DIR, image_filename)
                    pil_image.save(image_path, 'JPEG', quality=95)
                    
                    # Detect face
                    img_array = np.array(pil_image)
                    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    
                    if FACE_RECOGNITION_AVAILABLE and face_app:
                        try:
                            faces = face_app.get(img_bgr)
                            if len(faces) > 0:
                                face_registered = True
                                faces_detected += 1
                                print(f"✅ Face detected for {name} (ID: {student_id})")
                            else:
                                errors.append(f"Row {row_idx} ({name}): No face detected in image")
                        except Exception as e:
                            errors.append(f"Row {row_idx} ({name}): Face detection error: {str(e)}")
                    
                except Exception as e:
                    errors.append(f"Row {row_idx} ({name}): Image processing error: {str(e)}")
            
            # Create student record
            student = {
                "id": student_id,
                "name": name,
                "image": image_filename,
                "registered_at": datetime.now().isoformat(),
                "face_registered": face_registered
            }
            
            students.append(student)
            processed_count += 1
        
        save_students(students)
        
        return {
            "success": True,
            "processed": processed_count,
            "faces_detected": faces_detected,
            "errors": errors,
            "message": f"Processed {processed_count} students, {faces_detected} faces detected"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing faces sheet: {str(e)}")


@router.post("/excel/update-attendance")
async def update_attendance_excel(
    file: UploadFile = File(...),
    session_id: str = Form(...),
    class_name: str = Form(None),
    section: str = Form(None)
):
    """Update Attendance sheet with detected students (mark with +)"""
    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, PatternFill
        from fastapi.responses import FileResponse
        
        # Get session data
        session = None
        if session_id in active_sessions:
            session = active_sessions[session_id]
        else:
            sessions = load_sessions()
            session = next((s for s in sessions if s["id"] == session_id), None)
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Read Excel file
        content = await file.read()
        content_io = io.BytesIO(content)
        
        # Load workbook
        wb = openpyxl.load_workbook(content_io, keep_links=True)
        
        if 'Attendance' not in wb.sheetnames:
            raise HTTPException(status_code=400, detail="Attendance sheet not found in Excel file")
        
        ws_attendance = wb['Attendance']
        
        # Update class name and section if provided
        if class_name:
            ws_attendance['C1'] = class_name
        if section:
            ws_attendance['C2'] = section
        
        # Get all students
        students = load_students()
        student_lookup = {s["id"]: s for s in students}
        
        # Find where student list starts (after headers and instructions)
        start_row = 9  # After instructions
        
        # Clear existing student data (keep headers)
        for row_idx in range(start_row, ws_attendance.max_row + 1):
            ws_attendance[f'A{row_idx}'] = None
            ws_attendance[f'B{row_idx}'] = None
            ws_attendance[f'C{row_idx}'] = None
        
        # Populate student list
        row_idx = start_row
        for student in students:
            student_id = student["id"]
            student_name = student["name"]
            is_present = session["attendance"].get(student_id, {}).get("present", False)
            
            ws_attendance[f'A{row_idx}'] = student_id
            ws_attendance[f'B{row_idx}'] = student_name
            ws_attendance[f'C{row_idx}'] = "+" if is_present else ""
            
            # Style present students
            if is_present:
                fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                ws_attendance[f'A{row_idx}'].fill = fill
                ws_attendance[f'B{row_idx}'].fill = fill
                ws_attendance[f'C{row_idx}'].fill = fill
                ws_attendance[f'C{row_idx}'].font = Font(bold=True, color="006100")
            
            row_idx += 1
        
        # Save updated file
        updated_path = os.path.join(EXCEL_OUTPUT_DIR, f"attendance_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
        wb.save(updated_path)
        
        return FileResponse(
            updated_path,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename=f"attendance_{session_id}.xlsx"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error updating attendance Excel: {str(e)}")

