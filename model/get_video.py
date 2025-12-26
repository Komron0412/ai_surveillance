
import os
USE_CAMERA = False
VIDEO_DIR = 'videos'

# --- Utility Function to Find Video Files ---
def get_video_sources(directory):
    """Dynamically finds all video files in the specified directory."""
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv')
    sources = []

    if not os.path.isdir(directory):
        print(f"Error: Video directory '{directory}' not found.")
        return []

    print(f"Loading videos from: {directory}")
    for filename in os.listdir(directory):
        if filename.lower().endswith(video_extensions):
            sources.append(os.path.join(directory, filename))

    # Sort for consistent window naming
    sources.sort()
    return sources