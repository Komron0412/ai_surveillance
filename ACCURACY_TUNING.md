# Face Recognition Accuracy Tuning Guide

## Overview

This system uses YuNet (face detection) and SFace (face recognition) models. Accuracy can be improved by tuning various parameters and following best practices.

## Key Parameters

### 1. Distance Threshold (`distance_threshold`)
- **Default**: 1.1
- **Range**: 0.5 - 2.0
- **Lower values** = Stricter matching (fewer false positives, may miss some matches)
- **Higher values** = More lenient matching (catches more matches, may have false positives)
- **Recommended**: Start with 1.1, adjust based on results

### 2. Confidence Threshold (`confidence_threshold`)
- **Default**: 0.85 (85%)
- **Range**: 0.5 - 1.0
- **Higher values** = Requires more confidence for recognition
- **Lower values** = Accepts lower confidence matches
- **Recommended**: 0.85 for balanced accuracy

### 3. Detection Score Threshold (`detection_score_threshold`)
- **Default**: 0.6
- **Range**: 0.3 - 0.9
- **Higher values** = Only detects high-confidence faces (fewer false detections)
- **Lower values** = Detects more faces (may include false positives)
- **Recommended**: 0.6-0.7 for most cases

### 4. Minimum Face Size (`min_face_size`)
- **Default**: 50 pixels
- **Range**: 30 - 150 pixels
- **Higher values** = Ignores small/distant faces (improves accuracy)
- **Lower values** = Processes smaller faces (may reduce accuracy)
- **Recommended**: 50-80 pixels for good balance

## Accuracy Presets

### High Precision
- **Use case**: Security, access control
- **Settings**: Stricter thresholds, fewer false positives
- **Trade-off**: May miss some valid matches

### Balanced (Recommended)
- **Use case**: General surveillance
- **Settings**: Optimized for most scenarios
- **Trade-off**: Good balance between precision and recall

### High Recall
- **Use case**: Finding all instances of a person
- **Settings**: More lenient thresholds
- **Trade-off**: May have more false positives

## Best Practices for Maximum Accuracy

### 1. Multiple Images Per Person
- Upload **3-5 images** per person from different angles
- System automatically averages encodings for better accuracy
- Use clear, front-facing images when possible

### 2. Image Quality
- Use high-resolution images (minimum 200x200 pixels)
- Ensure good lighting and clear faces
- Avoid blurry, dark, or side-profile images

### 3. Face Size
- Faces should be at least 80x80 pixels in the image
- Larger faces = better recognition accuracy

### 4. Environment
- Good lighting improves detection
- Consistent lighting conditions help
- Avoid extreme angles or occlusions

### 5. Tuning Strategy
1. Start with **Balanced** preset
2. Test with known faces
3. If too many false positives → Lower distance threshold, raise confidence
4. If missing valid matches → Raise distance threshold, lower confidence
5. Fine-tune incrementally (0.1 steps)

## API Endpoints

### Get Current Configuration
```
GET /config
```

### Update Configuration
```
POST /config
Body: {
    "distance_threshold": 1.1,
    "confidence_threshold": 0.85,
    "detection_score_threshold": 0.6,
    "min_face_size": 50
}
```

### Apply Preset
```
POST /config/preset/{preset_name}
Presets: high_precision, balanced, high_recall
```

### Reset to Defaults
```
POST /config/reset
```

## Advanced Features

### Multiple Encodings Per Person
- System supports multiple encodings per person
- Automatically averages them for better accuracy
- Each uploaded image creates a new encoding
- View encoding count in Labels tab

### Top-K Matching
- System considers top 3 matches before deciding
- Requires significant gap between best and second-best match
- Prevents false matches when distances are close

### Confidence Scoring
- Each match gets a confidence score (0-100%)
- Must meet both distance AND confidence thresholds
- Provides additional validation layer

## Troubleshooting

### Too Many False Positives
- Lower `distance_threshold` (try 0.8-1.0)
- Raise `confidence_threshold` (try 0.9)
- Raise `detection_score_threshold` (try 0.7)
- Increase `min_face_size` (try 80-100)

### Missing Valid Matches
- Raise `distance_threshold` (try 1.3-1.5)
- Lower `confidence_threshold` (try 0.75)
- Lower `detection_score_threshold` (try 0.5)
- Decrease `min_face_size` (try 40)

### Poor Recognition Quality
- Upload more images per person (3-5 recommended)
- Use higher quality images
- Ensure faces are clear and well-lit
- Check that encodings are being averaged (see Labels tab)

## Configuration File

Configuration is saved in: `config/recognition_config.json`

You can edit this file directly or use the web interface Settings tab.

