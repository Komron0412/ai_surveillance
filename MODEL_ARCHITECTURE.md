# Face Recognition Model Architecture Explanation

## Overview

This system uses a **two-stage deep learning pipeline** for face recognition:
1. **YuNet** - Face Detection (finds faces in images)
2. **SFace** - Face Recognition (identifies who the face belongs to)

Both models are implemented using OpenCV's DNN (Deep Neural Network) module and use ONNX (Open Neural Network Exchange) format.

---

## Architecture Flow

```
Video Frame/Image
    ↓
[Stage 1: Face Detection - YuNet]
    ↓
Detected Face Regions (bounding boxes + landmarks)
    ↓
[Stage 2: Face Alignment & Cropping]
    ↓
Aligned Face Image
    ↓
[Stage 3: Feature Extraction - SFace]
    ↓
128-Dimensional Feature Vector (Face Embedding)
    ↓
[Stage 4: Distance Calculation]
    ↓
L2 (Euclidean) Distance to Known Faces
    ↓
[Stage 5: Matching & Recognition]
    ↓
Person Identity (or "Unknown")
```

---

## Stage 1: Face Detection (YuNet)

### What is YuNet?
- **YuNet** is a lightweight, fast face detection model
- Uses a single-stage detection approach (similar to YOLO)
- Optimized for real-time performance
- Model file: `face_detection_yunet_2023mar.onnx`

### How It Works:
1. **Input**: Raw image/video frame (any size)
2. **Processing**:
   - Model analyzes the entire image
   - Detects faces at multiple scales
   - Outputs bounding boxes with confidence scores
3. **Output**: For each detected face:
   - Bounding box coordinates (x, y, width, height)
   - Detection confidence score (0.0 - 1.0)
   - Facial landmarks (5 points: eyes, nose, mouth corners)

### Key Parameters:
- **`score_threshold`** (default: 0.6): Minimum confidence to consider a detection valid
  - Lower = more detections (but more false positives)
  - Higher = fewer detections (but more accurate)

### Code Implementation:
```python
detector = cv2.FaceDetectorYN_create(
    DETECTOR_MODEL, 
    "", 
    (0, 0), 
    score_threshold=0.6
)

# For each frame, update input size
detector.setInputSize((width, height))

# Detect faces
_, faces = detector.detect(frame)
# faces contains: [x, y, w, h, score, landmarks...]
```

---

## Stage 2: Face Alignment & Cropping

### Why Alignment?
- Faces can be at different angles (rotation, tilt)
- SFace works best with aligned, frontal faces
- Alignment improves recognition accuracy

### How It Works:
1. Uses facial landmarks from YuNet (eye positions, nose, mouth)
2. Calculates rotation angle needed to align face
3. Rotates and crops face to standard size
4. Normalizes lighting and orientation

### Code Implementation:
```python
# SFace recognizer handles alignment internally
aligned_face = recognizer.alignCrop(frame, face_data)
# Returns: 112x112 aligned face image
```

---

## Stage 3: Feature Extraction (SFace)

### What is SFace?
- **SFace** (SphereFace) is a face recognition model
- Generates 128-dimensional feature vectors (embeddings)
- These vectors represent unique facial features
- Model file: `face_recognition_sface_2021dec.onnx`

### How It Works:
1. **Input**: Aligned face image (112x112 pixels)
2. **Processing**:
   - Deep convolutional neural network
   - Extracts facial features (eyes, nose, mouth, face shape, etc.)
   - Compresses into 128 numbers (feature vector)
3. **Output**: 128-dimensional vector (face embedding)
   - Each number represents a learned facial feature
   - Similar faces have similar vectors
   - Different faces have different vectors

### Why 128 Dimensions?
- Balance between accuracy and efficiency
- Enough dimensions to capture unique features
- Small enough for fast comparison
- Standard in face recognition (FaceNet, ArcFace use similar)

### Code Implementation:
```python
recognizer = cv2.FaceRecognizerSF_create(RECOGNIZER_MODEL, "")

# Extract 128D feature vector
face_embedding = recognizer.feature(aligned_face)
# Returns: numpy array of shape (1, 128)
```

---

## Stage 4: Distance Calculation

### How Matching Works:
1. **Store Known Faces**: When you upload images, the system:
   - Detects face in image
   - Extracts 128D embedding
   - Stores in database with label (person's name)

2. **Compare New Face**: For each detected face:
   - Extract 128D embedding
   - Calculate distance to all known faces
   - Find the closest match

### Distance Metric: L2 (Euclidean) Distance

**Formula:**
```
distance = √[(x₁-x₂)² + (y₁-y₂)² + ... + (z₁-z₂)¹²⁸]
```

Where:
- `x₁, y₁, ..., z₁` = 128 numbers from new face
- `x₂, y₂, ..., z₂` = 128 numbers from known face

**In Code:**
```python
from numpy.linalg import norm

# Calculate L2 distance between new face and all known faces
distances = norm(known_encodings - current_encoding, axis=1)
# Returns: array of distances, one for each known face

# Find closest match
min_distance_index = np.argmin(distances)
min_distance = distances[min_distance_index]
```

### What Does Distance Mean?
- **Small distance (8-11)**: Very similar faces → Same person
- **Medium distance (11-15)**: Somewhat similar → Possibly same person
- **Large distance (15+)**: Different faces → Different person

---

## Stage 5: Matching & Recognition

### Threshold-Based Matching

The system uses a **distance threshold** to decide if a face matches:

```python
distance_threshold = 12.0  # Configurable (range: 10-15)

if min_distance <= distance_threshold:
    # Match found!
    person_name = known_faces[min_distance_index]
else:
    # No match
    person_name = "Unknown"
```

### Why Threshold?
- Accounts for variations in:
  - Lighting conditions
  - Face angle/pose
  - Expression
  - Age/time differences
  - Image quality

### Multiple Encodings Per Person

For better accuracy, the system supports multiple images per person:

1. **Upload multiple images** of the same person
2. **Each image creates a separate encoding**
3. **System can average encodings** for better matching
4. **Or compare against all encodings** and use best match

### Top-K Matching

The system considers the top 3 closest matches:

```python
# Get top 3 matches
top_k_indices = np.argsort(distances)[:3]

# Check if best match is significantly better than 2nd best
distance_gap = distances[top_k_indices[1]] - distances[top_k_indices[0]]

if distance_gap < 1.0:  # Too close
    # Be more cautious - might be ambiguous
    if min_distance > threshold * 0.95:
        reject_match()
```

This prevents false matches when multiple people look similar.

---

## Complete Processing Pipeline

### For Each Video Frame:

```python
1. Read frame from video source
   ↓
2. YuNet detects faces
   - Input: Full frame
   - Output: List of face detections with bounding boxes
   ↓
3. For each detected face:
   a. Validate bounding box (check size, position)
   ↓
   b. Align and crop face
      - Input: Face region from frame
      - Output: 112x112 aligned face
   ↓
   c. Extract 128D embedding
      - Input: Aligned face
      - Output: 128-dimensional vector
   ↓
   d. Calculate distances to known faces
      - Compare with all stored encodings
      - Find minimum distance
   ↓
   e. Check if distance < threshold
      - If yes: Assign person name
      - If no: Mark as "Unknown"
   ↓
   f. Draw bounding box and label on frame
   ↓
4. Return processed frame with annotations
```

---

## Model Files

### Required ONNX Models:
1. **`face_detection_yunet_2023mar.onnx`**
   - Size: ~340 KB
   - Purpose: Face detection
   - Location: `model/trained_model/`

2. **`face_recognition_sface_2021dec.onnx`**
   - Size: ~10 MB
   - Purpose: Face recognition
   - Location: `model/trained_model/`

### Model Loading:
```python
# Models are loaded once at startup
detector = cv2.FaceDetectorYN_create(detector_model_path, ...)
recognizer = cv2.FaceRecognizerSF_create(recognizer_model_path, "")

# Models are thread-safe (use locks for concurrent access)
```

---

## Performance Optimizations

### 1. Thread-Safe Processing
- Models are not thread-safe by design
- Uses `threading.Lock()` to prevent concurrent access
- Ensures only one thread uses models at a time

### 2. Frame Rate Control
- Limits processing to 30 FPS max
- Prevents CPU overload
- Maintains real-time performance

### 3. Face Size Filtering
- Ignores faces smaller than 50 pixels
- Ignores faces larger than 2000 pixels
- Reduces false detections and improves accuracy

### 4. Batch Processing
- Processes multiple video streams simultaneously
- Each stream has its own processor thread
- Efficient resource utilization

---

## Configuration Parameters

### Detection Parameters:
- **`detection_score_threshold`** (0.6): Minimum confidence for face detection
- **`min_face_size`** (50): Minimum face size in pixels
- **`max_face_size`** (2000): Maximum face size in pixels

### Recognition Parameters:
- **`distance_threshold`** (12.0): Maximum distance for a match (range: 10-15)
- **`confidence_threshold`** (0.85): Minimum confidence (informational)
- **`top_k_matches`** (3): Number of top matches to consider

### Tuning Tips:
- **Too many false positives?** → Increase `distance_threshold`
- **Missing valid matches?** → Decrease `distance_threshold`
- **Too many false detections?** → Increase `detection_score_threshold`
- **Missing small faces?** → Decrease `min_face_size`

---

## Database Storage

### Face Encodings Table:
```sql
CREATE TABLE face_encodings (
    id INTEGER PRIMARY KEY,
    label TEXT NOT NULL,           -- Person's name
    encoding BLOB NOT NULL,        -- 128D vector (as bytes)
    image_path TEXT,               -- Path to source image
    created_at TIMESTAMP
)
```

### How Encodings Are Stored:
1. Extract 128D vector from uploaded image
2. Convert numpy array to bytes: `encoding.tobytes()`
3. Store in database as BLOB
4. When loading: `np.frombuffer(bytes, dtype=np.float32).reshape(1, 128)`

### Multiple Encodings:
- Each uploaded image creates a new encoding
- Same person can have multiple encodings
- System can average them or use best match

---

## Example: Complete Recognition Flow

### Scenario: Recognizing "John" in a video frame

```
1. Video Frame Input:
   - Resolution: 1920x1080
   - Contains multiple people

2. YuNet Detection:
   - Detects 3 faces
   - Face 1: x=100, y=200, w=150, h=150, score=0.95
   - Face 2: x=500, y=300, w=140, h=140, score=0.87
   - Face 3: x=800, y=150, w=160, h=160, score=0.92

3. For Face 1:
   a. Align & Crop → 112x112 aligned face
   b. Extract embedding → [0.23, -0.45, 0.67, ..., 0.12] (128 numbers)
   c. Compare with known faces:
      - Distance to "John": 10.5
      - Distance to "Mary": 15.2
      - Distance to "Bob": 18.7
   d. Minimum distance: 10.5 (to "John")
   e. Check: 10.5 <= 12.0? → YES
   f. Result: "JOHN" ✓

4. For Face 2:
   a. Extract embedding → [0.31, -0.38, 0.71, ..., 0.08]
   c. Compare:
      - Distance to "John": 16.3
      - Distance to "Mary": 11.2
      - Distance to "Bob": 19.1
   d. Minimum distance: 11.2 (to "Mary")
   e. Check: 11.2 <= 12.0? → YES
   f. Result: "MARY" ✓

5. For Face 3:
   a. Extract embedding → [0.19, -0.52, 0.64, ..., 0.15]
   c. Compare:
      - Distance to "John": 14.8
      - Distance to "Mary": 17.2
      - Distance to "Bob": 13.5
   d. Minimum distance: 13.5 (to "Bob")
   e. Check: 13.5 <= 12.0? → NO
   f. Result: "Unknown" ✗

6. Draw Results:
   - Face 1: Green box with "JOHN" label
   - Face 2: Green box with "MARY" label
   - Face 3: Red box with "Unknown" label
```

---

## Advantages of This Architecture

1. **Fast**: Real-time processing (30+ FPS)
2. **Accurate**: State-of-the-art models (YuNet + SFace)
3. **Lightweight**: Small model sizes, low memory usage
4. **Flexible**: Works with images, videos, webcams, IP cameras
5. **Scalable**: Can handle multiple streams simultaneously
6. **Tunable**: Many parameters for fine-tuning accuracy

---

## Limitations

1. **Requires clear face visibility**: Works best with frontal faces
2. **Lighting sensitive**: Poor lighting reduces accuracy
3. **Distance threshold is critical**: Must be tuned for your use case
4. **Multiple encodings help**: Single image per person may not be enough
5. **Not perfect**: Some false positives/negatives are expected

---

## Summary

The system uses a **two-stage deep learning pipeline**:
- **YuNet** finds faces (detection)
- **SFace** identifies faces (recognition)

The recognition works by:
1. Converting faces to 128D vectors
2. Comparing vectors using L2 distance
3. Matching if distance is below threshold

This is a standard, proven approach used in many face recognition systems!

