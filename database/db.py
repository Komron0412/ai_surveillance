import sqlite3
import numpy as np
import os
import json
from datetime import datetime
from typing import List, Optional, Tuple

# Database file path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(project_root, 'face_encodings.db')


def get_db_connection():
    """Get database connection"""
    # Ensure directory exists
    db_dir = os.path.dirname(DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    """Initialize database tables"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create face_encodings table (supports multiple encodings per person)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS face_encodings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT NOT NULL,
            encoding BLOB NOT NULL,
            image_path TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(label, image_path)
        )
    ''')
    
    # Create index for faster lookups
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_label ON face_encodings(label)
    ''')
    
    # Create video_uploads table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS video_uploads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            processed BOOLEAN DEFAULT 0
        )
    ''')
    
    conn.commit()
    conn.close()
    print("Database initialized successfully")


def add_face_encoding(label: str, encoding: np.ndarray, image_path: Optional[str] = None) -> bool:
    """Add a face encoding to the database (supports multiple encodings per person)"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Convert numpy array to bytes
        encoding_bytes = encoding.tobytes()
        
        # Check if this exact image_path already exists for this label
        if image_path:
            cursor.execute('SELECT id FROM face_encodings WHERE label = ? AND image_path = ?', (label, image_path))
            existing = cursor.fetchone()
            
            if existing:
                # Update existing encoding for this image
                cursor.execute('''
                    UPDATE face_encodings 
                    SET encoding = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE label = ? AND image_path = ?
                ''', (encoding_bytes, label, image_path))
            else:
                # Insert new encoding (allows multiple per person)
                cursor.execute('''
                    INSERT INTO face_encodings (label, encoding, image_path)
                    VALUES (?, ?, ?)
                ''', (label, encoding_bytes, image_path))
        else:
            # If no image_path, check if label exists without image_path
            cursor.execute('SELECT id FROM face_encodings WHERE label = ? AND image_path IS NULL', (label,))
            existing = cursor.fetchone()
            
            if existing:
                # Update existing encoding
                cursor.execute('''
                    UPDATE face_encodings 
                    SET encoding = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE label = ? AND image_path IS NULL
                ''', (encoding_bytes, label))
            else:
                # Insert new encoding
                cursor.execute('''
                    INSERT INTO face_encodings (label, encoding, image_path)
                    VALUES (?, ?, ?)
                ''', (label, encoding_bytes, image_path))
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error adding face encoding: {e}")
        return False


def get_face_encoding(label: str) -> Optional[np.ndarray]:
    """Get face encoding by label"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT encoding FROM face_encodings WHERE label = ?', (label,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            encoding_bytes = row[0]
            encoding = np.frombuffer(encoding_bytes, dtype=np.float32)
            return encoding.reshape(1, -1)
        return None
    except Exception as e:
        print(f"Error getting face encoding: {e}")
        return None


def get_all_face_encodings(use_average: bool = True) -> Tuple[np.ndarray, List[str]]:
    """Get all face encodings and labels
    
    Args:
        use_average: If True, average multiple encodings per person for better accuracy
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        if use_average:
            # Group by label and average encodings for each person
            cursor.execute('''
                SELECT label, encoding FROM face_encodings
                ORDER BY label
            ''')
            rows = cursor.fetchall()
            conn.close()
            
            if not rows:
                return np.array([]), []
            
            # Group encodings by label
            label_encodings = {}
            for row in rows:
                label = row[0]
                encoding_bytes = row[1]
                encoding = np.frombuffer(encoding_bytes, dtype=np.float32)
                
                if label not in label_encodings:
                    label_encodings[label] = []
                label_encodings[label].append(encoding)
            
            # Average encodings for each label
            encodings = []
            labels = []
            for label, encoding_list in label_encodings.items():
                if len(encoding_list) > 1:
                    # Average multiple encodings
                    avg_encoding = np.mean(encoding_list, axis=0)
                    encodings.append(avg_encoding)
                else:
                    encodings.append(encoding_list[0])
                labels.append(label)
            
            if encodings:
                encodings = np.vstack(encodings)
        else:
            # Return all encodings separately (one per row)
            cursor.execute('SELECT label, encoding FROM face_encodings')
            rows = cursor.fetchall()
            conn.close()
            
            if not rows:
                return np.array([]), []
            
            encodings = []
            labels = []
            
            for row in rows:
                labels.append(row[0])
                encoding_bytes = row[1]
                encoding = np.frombuffer(encoding_bytes, dtype=np.float32)
                encodings.append(encoding)
            
            if encodings:
                encodings = np.vstack(encodings)
        
        return encodings, labels
    except Exception as e:
        print(f"Error getting all face encodings: {e}")
        return np.array([]), []


def search_face_by_label(label: str) -> Optional[dict]:
    """Search for face encoding by label (case-insensitive)"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, label, image_path, created_at, updated_at 
            FROM face_encodings 
            WHERE LOWER(label) LIKE LOWER(?)
        ''', (f'%{label}%',))
        
        rows = cursor.fetchall()
        conn.close()
        
        results = []
        for row in rows:
            results.append({
                'id': row[0],
                'label': row[1],
                'image_path': row[2],
                'created_at': row[3],
                'updated_at': row[4]
            })
        
        return results
    except Exception as e:
        print(f"Error searching face: {e}")
        return []


def get_all_labels() -> List[str]:
    """Get all unique labels from database"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT DISTINCT label FROM face_encodings ORDER BY label')
        rows = cursor.fetchall()
        conn.close()
        
        return [row[0] for row in rows]
    except Exception as e:
        print(f"Error getting labels: {e}")
        return []


def get_encoding_count(label: str) -> int:
    """Get number of encodings for a specific label"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM face_encodings WHERE label = ?', (label,))
        count = cursor.fetchone()[0]
        conn.close()
        
        return count
    except Exception as e:
        print(f"Error getting encoding count: {e}")
        return 0


def get_label_images(label: str) -> List[dict]:
    """Get all image paths for a specific label"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT image_path, created_at 
            FROM face_encodings 
            WHERE label = ? AND image_path IS NOT NULL
            ORDER BY created_at DESC
        ''', (label,))
        
        rows = cursor.fetchall()
        conn.close()
        
        images = []
        for row in rows:
            images.append({
                'image_path': row[0],
                'created_at': row[1]
            })
        
        return images
    except Exception as e:
        print(f"Error getting label images: {e}")
        return []


def delete_face_encoding(label: str) -> bool:
    """Delete a face encoding by label"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM face_encodings WHERE label = ?', (label,))
        conn.commit()
        deleted = cursor.rowcount > 0
        conn.close()
        
        return deleted
    except Exception as e:
        print(f"Error deleting face encoding: {e}")
        return False


def add_video_upload(filename: str, file_path: str) -> int:
    """Add a video upload record"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO video_uploads (filename, file_path)
            VALUES (?, ?)
        ''', (filename, file_path))
        
        conn.commit()
        video_id = cursor.lastrowid
        conn.close()
        
        return video_id
    except Exception as e:
        print(f"Error adding video upload: {e}")
        return -1


def get_video_uploads() -> List[dict]:
    """Get all video uploads"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM video_uploads ORDER BY uploaded_at DESC')
        rows = cursor.fetchall()
        conn.close()
        
        videos = []
        for row in rows:
            videos.append({
                'id': row[0],
                'filename': row[1],
                'file_path': row[2],
                'uploaded_at': row[3],
                'processed': bool(row[4])
            })
        
        return videos
    except Exception as e:
        print(f"Error getting video uploads: {e}")
        return []


# Initialize database on import
init_database()

