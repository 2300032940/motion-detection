import cv2
import numpy as np

def get_video_source(source=0):
    """
    Initialize video capture from webcam or video file.
    :param source: 0 for webcam, or path to video file
    :return: cv2.VideoCapture object
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError("Unable to open video source")
    return cap

def create_subtractor(method='MOG2'):
    """
    Create background subtractor.
    :param method: 'MOG2' or 'KNN'
    :return: Background subtractor object
    """
    if method == 'MOG2':
        return cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50, detectShadows=True)
    elif method == 'KNN':
        return cv2.createBackgroundSubtractorKNN(history=100, dist2Threshold=400.0, detectShadows=True)
    else:
        raise ValueError("Invalid method. Choose 'MOG2' or 'KNN'")

def apply_morphology(mask, kernel_size=3):
    """
    Apply morphological operations to remove noise.
    :param mask: Foreground mask
    :param kernel_size: Size of the kernel for morphological operations
    :return: Processed mask
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    # Close operation to fill small holes
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # Open operation to remove small noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask

def find_contours(mask):
    """
    Find contours in the mask.
    :param mask: Processed foreground mask
    :return: List of contours
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours

def draw_bounding_boxes(frame, contours, min_area=500):
    """
    Draw bounding boxes around contours that meet the minimum area threshold.
    :param frame: Original frame
    :param contours: List of contours
    :param min_area: Minimum area for a contour to be considered motion
    """
    for contour in contours:
        if cv2.contourArea(contour) > min_area:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

def main():
    """
    Main function to run motion detection.
    """
    # Parameters (can be tuned)
    source = 0  # 0 for webcam, or 'path/to/video.mp4' for video file
    method = 'MOG2'  # 'MOG2' or 'KNN'
    kernel_size = 3
    min_area = 500

    # Initialize video capture
    cap = get_video_source(source)

    # Create background subtractor
    subtractor = create_subtractor(method)

    print("Motion Detection started. Press 'q' to exit.")

    while True:
        # Read frame
        ret, frame = cap.read()
        if not ret:
            print("End of video or unable to read frame.")
            break

        # Apply background subtraction
        fg_mask = subtractor.apply(frame)

        # Apply morphological operations for noise removal
        fg_mask = apply_morphology(fg_mask, kernel_size)

        # Find contours
        contours = find_contours(fg_mask)

        # Draw bounding boxes
        draw_bounding_boxes(frame, contours, min_area)

        # Display the result
        cv2.imshow('Motion Detection', frame)

        # Exit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Motion Detection stopped.")

if __name__ == "__main__":
    main()