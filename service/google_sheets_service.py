"""
Google Sheets Service - Handles Google Sheets API operations
"""
import os
import json
from typing import List, Dict, Optional
from google.oauth2.credentials import Credentials
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import requests
from PIL import Image
import io

# Google Sheets API scope
SCOPES = ['https://www.googleapis.com/auth/spreadsheets', 'https://www.googleapis.com/auth/drive']

# Service account credentials (optional - can use OAuth2 instead)
CREDENTIALS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'credentials')
os.makedirs(CREDENTIALS_DIR, exist_ok=True)
SERVICE_ACCOUNT_FILE = os.path.join(CREDENTIALS_DIR, 'service_account.json')

def get_google_sheets_service(credentials_json: Optional[str] = None):
    """
    Get Google Sheets API service instance
    
    Args:
        credentials_json: JSON string of service account credentials or OAuth2 token
        
    Returns:
        Google Sheets API service instance
    """
    creds = None
    
    # Try service account first
    if os.path.exists(SERVICE_ACCOUNT_FILE):
        try:
            creds = service_account.Credentials.from_service_account_file(
                SERVICE_ACCOUNT_FILE, scopes=SCOPES
            )
        except Exception as e:
            print(f"⚠️ Error loading service account: {e}")
    
    # Try provided credentials JSON
    if not creds and credentials_json:
        try:
            creds_data = json.loads(credentials_json)
            if 'type' in creds_data and creds_data['type'] == 'service_account':
                creds = service_account.Credentials.from_service_account_info(
                    creds_data, scopes=SCOPES
                )
            else:
                # OAuth2 credentials
                creds = Credentials.from_authorized_user_info(creds_data, SCOPES)
        except Exception as e:
            print(f"⚠️ Error loading provided credentials: {e}")
    
    if not creds:
        raise Exception("No valid Google credentials found. Please provide service account credentials or OAuth2 token.")
    
    try:
        service = build('sheets', 'v4', credentials=creds)
        return service
    except Exception as e:
        raise Exception(f"Error building Google Sheets service: {e}")


def get_google_drive_service(credentials_json: Optional[str] = None):
    """
    Get Google Drive API service instance
    
    Args:
        credentials_json: JSON string of service account credentials or OAuth2 token
        
    Returns:
        Google Drive API service instance
    """
    creds = None
    
    # Try service account first
    if os.path.exists(SERVICE_ACCOUNT_FILE):
        try:
            creds = service_account.Credentials.from_service_account_file(
                SERVICE_ACCOUNT_FILE, scopes=SCOPES
            )
        except Exception as e:
            print(f"⚠️ Error loading service account: {e}")
    
    # Try provided credentials JSON
    if not creds and credentials_json:
        try:
            creds_data = json.loads(credentials_json)
            if 'type' in creds_data and creds_data['type'] == 'service_account':
                creds = service_account.Credentials.from_service_account_info(
                    creds_data, scopes=SCOPES
                )
            else:
                # OAuth2 credentials
                creds = Credentials.from_authorized_user_info(creds_data, SCOPES)
        except Exception as e:
            print(f"⚠️ Error loading provided credentials: {e}")
    
    if not creds:
        raise Exception("No valid Google credentials found.")
    
    try:
        service = build('drive', 'v3', credentials=creds)
        return service
    except Exception as e:
        raise Exception(f"Error building Google Drive service: {e}")


def upload_image_to_drive(service, image_bytes: bytes, filename: str, folder_id: Optional[str] = None) -> str:
    """
    Upload image to Google Drive and return public URL
    
    Args:
        service: Google Drive API service
        image_bytes: Image file bytes
        filename: Name for the file
        folder_id: Optional folder ID to upload to
        
    Returns:
        Public URL of uploaded image
    """
    try:
        from googleapiclient.http import MediaIoBaseUpload
        
        file_metadata = {
            'name': filename,
        }
        if folder_id:
            file_metadata['parents'] = [folder_id]
        
        media = MediaIoBaseUpload(io.BytesIO(image_bytes), mimetype='image/jpeg', resumable=True)
        
        file = service.files().create(
            body=file_metadata,
            media_body=media,
            fields='id',
            supportsAllDrives=True
        ).execute()
        
        file_id = file.get('id')
        
        # Make file publicly accessible
        service.permissions().create(
            fileId=file_id,
            body={'role': 'reader', 'type': 'anyone'},
            supportsAllDrives=True
        ).execute()
        
        # Return public URL
        return f'https://drive.google.com/uc?export=view&id={file_id}'
        
    except HttpError as error:
        raise Exception(f"Error uploading image to Drive: {error}")


def insert_face_images_to_sheet(service, spreadsheet_id: str, face_images: List[Dict], credentials_json: Optional[str] = None, start_row: int = 7, drive_folder_id: Optional[str] = None):
    """
    Insert detected face images into Google Sheets Faces sheet
    
    Args:
        service: Google Sheets API service
        spreadsheet_id: Spreadsheet ID
        face_images: List of dicts with 'image_bytes', 'bbox' (optional)
        credentials_json: Credentials for Drive service
        start_row: Starting row number (default 7)
    """
    try:
        # First, upload images to Drive and get URLs
        drive_service = get_google_drive_service(credentials_json)
        image_urls = []
        
        for idx, face_data in enumerate(face_images):
            image_bytes = face_data.get('image_bytes')
            if not image_bytes:
                continue
            
            filename = f"face_{idx + 1}_{start_row + idx}.jpg"
            try:
                image_url = upload_image_to_drive(drive_service, image_bytes, filename, drive_folder_id)
                image_urls.append({
                    'row': start_row + idx,
                    'url': image_url
                })
            except Exception as e:
                print(f"⚠️ Error uploading face {idx + 1}: {e}")
                continue
        
        # Insert images into Google Sheets using insertImage requests
        image_requests = []
        for img_data in image_urls:
            image_requests.append({
                'insertImage': {
                    'sheetId': 0,  # Faces sheet
                    'uri': img_data['url'],
                    'cell': {
                        'rowIndex': img_data['row'] - 1,  # 0-indexed
                        'columnIndex': 0  # Column A
                    },
                    'width': 100,  # pixels
                    'height': 100  # pixels
                }
            })
        
        if image_requests:
            service.spreadsheets().batchUpdate(
                spreadsheetId=spreadsheet_id,
                body={'requests': image_requests}
            ).execute()
        
        return len(image_urls)
        
    except HttpError as error:
        raise Exception(f"Error inserting images to sheet: {error}")


def copy_students_to_attendance_sheet(service, spreadsheet_id: str):
    """
    Copy student IDs and names from Faces sheet to Attendance sheet
    
    Args:
        service: Google Sheets API service
        spreadsheet_id: Spreadsheet ID
    """
    try:
        # Read Faces sheet (from row 7 onwards)
        faces_data = read_faces_sheet(service, spreadsheet_id)
        
        # Prepare values for Attendance sheet (starting from row 9)
        values = []
        for student in faces_data:
            student_id = student.get('student_id', '')
            student_name = student.get('name', '')
            if student_id and student_name:
                values.append([student_id, student_name, ''])  # Empty attendance column
        
        if values:
            # Clear existing data first
            clear_range = f'Attendance!A9:C{9 + len(values) + 100}'
            service.spreadsheets().values().clear(
                spreadsheetId=spreadsheet_id,
                range=clear_range
            ).execute()
            
            # Write new data
            body = {'values': values}
            service.spreadsheets().values().update(
                spreadsheetId=spreadsheet_id,
                range=f'Attendance!A9:C{8 + len(values)}',
                valueInputOption='RAW',
                body=body
            ).execute()
        
        return len(values)
        
    except HttpError as error:
        raise Exception(f"Error copying students to Attendance sheet: {error}")


def create_template_sheet(service, title: str = "Attendance Template") -> str:
    """
    Create a new Google Sheet with Faces and Attendance sheets
    
    Returns:
        Spreadsheet ID
    """
    try:
        spreadsheet = {
            'properties': {
                'title': title
            },
            'sheets': [
                {
                    'properties': {
                        'title': 'Faces',
                        'gridProperties': {
                            'rowCount': 1000,
                            'columnCount': 10
                        }
                    }
                },
                {
                    'properties': {
                        'title': 'Attendance',
                        'gridProperties': {
                            'rowCount': 1000,
                            'columnCount': 10
                        }
                    }
                }
            ]
        }
        
        spreadsheet = service.spreadsheets().create(body=spreadsheet).execute()
        spreadsheet_id = spreadsheet.get('spreadsheetId')
        
        # Set up Faces sheet
        setup_faces_sheet(service, spreadsheet_id)
        
        # Set up Attendance sheet
        setup_attendance_sheet(service, spreadsheet_id)
        
        return spreadsheet_id
        
    except HttpError as error:
        raise Exception(f"Error creating Google Sheet: {error}")


def setup_faces_sheet(service, spreadsheet_id: str):
    """Set up the Faces sheet with headers and instructions"""
    try:
        # Headers
        values = [
            ['Face Image', 'Student Name', 'Student ID'],
            ['Instructions:', '', ''],
            ['1. Upload class photo - faces will be detected and inserted automatically', '', ''],
            ['2. Write your name in column B next to your face', '', ''],
            ['3. Write your student ID in column C', '', ''],
            ['4. After all students fill their info, copy to Attendance sheet', '', '']
        ]
        
        body = {
            'values': values
        }
        
        # Format headers
        format_requests_faces = [
            {
                'repeatCell': {
                    'range': {
                        'sheetId': 0,  # Faces sheet
                        'startRowIndex': 0,
                        'endRowIndex': 1,
                        'startColumnIndex': 0,
                        'endColumnIndex': 3
                    },
                    'cell': {
                        'userEnteredFormat': {
                            'backgroundColor': {'red': 0.21, 'green': 0.38, 'blue': 0.57},
                            'textFormat': {'foregroundColor': {'red': 1.0, 'green': 1.0, 'blue': 1.0}, 'bold': True}
                        }
                    },
                    'fields': 'userEnteredFormat(backgroundColor,textFormat)'
                }
            },
            {
                'updateDimensionProperties': {
                    'range': {
                        'sheetId': 0,
                        'dimension': 'COLUMNS',
                        'startIndex': 0,
                        'endIndex': 3
                    },
                    'properties': {
                        'pixelSize': 200
                    },
                    'fields': 'pixelSize'
                }
            }
        ]
        
        service.spreadsheets().values().update(
            spreadsheetId=spreadsheet_id,
            range='Faces!A1:C6',
            valueInputOption='RAW',
            body=body
        ).execute()
        
        service.spreadsheets().batchUpdate(
            spreadsheetId=spreadsheet_id,
            body={'requests': format_requests_faces}
        ).execute()
        
    except HttpError as error:
        raise Exception(f"Error setting up Faces sheet: {error}")


def setup_attendance_sheet(service, spreadsheet_id: str):
    """Set up the Attendance sheet with headers"""
    try:
        values = [
            ['Class Name:', ''],
            ['Section:', ''],
            ['', ''],
            ['Student ID', 'Student Name', 'Attendance'],
            ['Instructions:', '', ''],
            ['1. Fill in Class Name and Section in row 1-2', '', ''],
            ['2. Student list will be auto-populated from Faces sheet', '', ''],
            ['3. System will mark "+" in Attendance column when student is detected', '', '']
        ]
        
        body = {
            'values': values
        }
        
        # Format headers
        format_requests_attendance = [
            {
                'repeatCell': {
                    'range': {
                        'sheetId': 1,  # Attendance sheet
                        'startRowIndex': 3,
                        'endRowIndex': 4,
                        'startColumnIndex': 0,
                        'endColumnIndex': 3
                    },
                    'cell': {
                        'userEnteredFormat': {
                            'backgroundColor': {'red': 0.21, 'green': 0.38, 'blue': 0.57},
                            'textFormat': {'foregroundColor': {'red': 1.0, 'green': 1.0, 'blue': 1.0}, 'bold': True}
                        }
                    },
                    'fields': 'userEnteredFormat(backgroundColor,textFormat)'
                }
            },
            {
                'updateDimensionProperties': {
                    'range': {
                        'sheetId': 1,
                        'dimension': 'COLUMNS',
                        'startIndex': 0,
                        'endIndex': 3
                    },
                    'properties': {
                        'pixelSize': 200
                    },
                    'fields': 'pixelSize'
                }
            }
        ]
        
        service.spreadsheets().values().update(
            spreadsheetId=spreadsheet_id,
            range='Attendance!A1:C8',
            valueInputOption='RAW',
            body=body
        ).execute()
        
        service.spreadsheets().batchUpdate(
            spreadsheetId=spreadsheet_id,
            body={'requests': format_requests_attendance}
        ).execute()
        
    except HttpError as error:
        raise Exception(f"Error setting up Attendance sheet: {error}")


def read_faces_sheet(service, spreadsheet_id: str) -> List[Dict]:
    """
    Read data from Faces sheet
    
    Returns:
        List of student data dictionaries
    """
    try:
        # Read from row 7 onwards (after instructions)
        range_name = 'Faces!A7:C1000'
        result = service.spreadsheets().values().get(
            spreadsheetId=spreadsheet_id,
            range=range_name
        ).execute()
        
        values = result.get('values', [])
        students = []
        
        for row in values:
            if len(row) < 2:  # Need at least name
                continue
            
            image_url = row[0].strip() if len(row) > 0 and row[0] else None
            name = row[1].strip() if len(row) > 1 and row[1] else None
            student_id = row[2].strip() if len(row) > 2 and row[2] else None
            
            if not name:
                continue
            
            students.append({
                'image_url': image_url,
                'name': name,
                'student_id': student_id
            })
        
        return students
        
    except HttpError as error:
        raise Exception(f"Error reading Faces sheet: {error}")


def download_image_from_url(url: str) -> Optional[bytes]:
    """Download image from URL (supports Google Drive, direct URLs, etc.)"""
    try:
        # Handle Google Drive URLs
        if 'drive.google.com' in url:
            # Convert sharing link to direct download link
            if '/file/d/' in url:
                file_id = url.split('/file/d/')[1].split('/')[0]
                url = f'https://drive.google.com/uc?export=download&id={file_id}'
        
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
        # Verify it's an image
        img = Image.open(io.BytesIO(response.content))
        if img.format not in ['JPEG', 'PNG', 'JPG']:
            return None
        
        return response.content
        
    except Exception as e:
        print(f"⚠️ Error downloading image from {url}: {e}")
        return None


def update_attendance_sheet(service, spreadsheet_id: str, students: List[Dict], 
                           attendance_data: Dict[str, bool], class_name: str = '', section: str = '', mark_type: str = '+'):
    """
    Update Attendance sheet with student list and attendance marks
    
    Args:
        service: Google Sheets API service
        spreadsheet_id: Spreadsheet ID
        students: List of student dictionaries with 'id' and 'name'
        attendance_data: Dictionary mapping student_id to present (True/False)
        class_name: Class name
        section: Section
        mark_type: Mark to use for present students ('+' or '1')
    """
    try:
        # Update class name and section
        if class_name or section:
            update_values = []
            if class_name:
                update_values.append([class_name])
            else:
                update_values.append([''])
            if section:
                update_values.append([section])
            else:
                update_values.append([''])
            
            service.spreadsheets().values().update(
                spreadsheetId=spreadsheet_id,
                range='Attendance!C1:C2',
                valueInputOption='RAW',
                body={'values': update_values}
            ).execute()
        
        # Prepare student data (starting from row 9, after instructions)
        values = []
        for student in students:
            student_id = student.get('id') or student.get('student_id', '')
            student_name = student.get('name', '')
            is_present = attendance_data.get(student_id, False)
            
            # Use mark_type ("+" or "1") for present students
            attendance_mark = mark_type if is_present else ''
            values.append([
                student_id,
                student_name,
                attendance_mark
            ])
        
        # Clear existing data first (row 9 onwards)
        clear_range = f'Attendance!A9:C{9 + len(students) + 100}'
        service.spreadsheets().values().clear(
            spreadsheetId=spreadsheet_id,
            range=clear_range
        ).execute()
        
        # Write new data
        if values:
            body = {'values': values}
            service.spreadsheets().values().update(
                spreadsheetId=spreadsheet_id,
                range=f'Attendance!A9:C{8 + len(values)}',
                valueInputOption='RAW',
                body=body
            ).execute()
            
            # Format present students (green background)
            if any(attendance_data.get(s.get('id') or s.get('student_id', ''), False) for s in students):
                format_requests = []
                for idx, student in enumerate(students):
                    student_id = student.get('id') or student.get('student_id', '')
                    if attendance_data.get(student_id, False):
                        format_requests.append({
                            'repeatCell': {
                                'range': {
                                    'sheetId': 1,  # Attendance sheet
                                    'startRowIndex': 8 + idx,
                                    'endRowIndex': 9 + idx,
                                    'startColumnIndex': 0,
                                    'endColumnIndex': 3
                                },
                                'cell': {
                                    'userEnteredFormat': {
                                        'backgroundColor': {'red': 0.78, 'green': 0.94, 'blue': 0.81}
                                    }
                                },
                                'fields': 'userEnteredFormat.backgroundColor'
                            }
                        })
                
                if format_requests:
                    service.spreadsheets().batchUpdate(
                        spreadsheetId=spreadsheet_id,
                        body={'requests': format_requests}
                    ).execute()
        
    except HttpError as error:
        raise Exception(f"Error updating Attendance sheet: {error}")

