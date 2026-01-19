# Motion Detection using Background Subtraction

This is a Python project that demonstrates motion detection using OpenCV's background subtraction techniques.

## Requirements

- Python 3.x
- OpenCV

## Installation

1. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Usage

Run the script:
```
python motion_detection.py
```

By default, it captures from webcam (source=0). To use a video file, modify the `source` parameter in the script.

Press 'q' to exit the application.

## Features

- Background subtraction using MOG2 or KNN
- Morphological operations for noise removal
- Contour detection for moving objects
- Bounding boxes around detected motion
- Real-time display

## Parameters

You can tune the following parameters in the script:
- `method`: 'MOG2' or 'KNN' for background subtraction
- `kernel_size`: Size of morphological kernel
- `min_area`: Minimum contour area to consider as motion