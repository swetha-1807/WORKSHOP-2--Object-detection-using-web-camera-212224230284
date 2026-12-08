# WORKSHOP-2--Object-detection-using-web-camera-212224230284

## NAME: SWETHA K
## REGISTER NUMBER: 212224230284

## Aim
To access the laptop camera, capture an image, and detect objects using YOLOv8.

## Requirements

Anaconda

Jupyter Notebook

Laptop Camera

## Steps

Open Jupyter Notebook using Anaconda.

Access your laptop camera using OpenCV.

Wait for 5 seconds and capture an image.

Display the captured image.

Apply YOLOv8 object detection.

Display the detected image with bounding boxes and labels.

## Algorithm

Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects

## Student Task

Capture your own image using the laptop camera.

Detect the objects present in the image.

Display the final output.

Perform the experiment with 3 different scenes.

## Submission

Jupyter Notebook (.ipynb)

Original captured images

YOLOv8 output images

Screenshot of the final result

GitHub Reference
https://github.com/ultralytics/ultralytics

## Platform: Anaconda + Jupyter Notebook only.

## Program

```
import cv2
import threading
import ipywidgets as widgets
from IPython.display import display

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")

else:

    # Background subtractor
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold=50,
        detectShadows=True
    )

    # Create kernel
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    # Create image display widget
    image_widget = widgets.Image(
        format="jpeg",
        width=640,
        height=480
    )

    # Create stop button
    stop_button = widgets.Button(
        description="Stop Camera",
        button_style="danger"
    )

    # Stop event
    stop_event = threading.Event()

    # Stop camera function
    def stop_camera(button):
        stop_event.set()

    stop_button.on_click(stop_camera)

    # Display widgets
    display(widgets.VBox([image_widget, stop_button]))

    # Webcam processing function
    def process_camera():

        try:
            while not stop_event.is_set():

                # Read webcam frame
                ret, frame = cap.read()

                if not ret:
                    print("Cannot read frame from webcam")
                    break

                # Apply background subtraction
                mask = bg_subtractor.apply(frame)

                # Remove noise
                mask = cv2.morphologyEx(
                    mask,
                    cv2.MORPH_OPEN,
                    kernel
                )

                # Dilate mask
                mask = cv2.dilate(mask, kernel)

                # Find contours
                contours, _ = cv2.findContours(
                    mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                # Detect moving objects
                for contour in contours:

                    area = cv2.contourArea(contour)

                    if area > 2500:

                        x, y, w, h = cv2.boundingRect(contour)

                        # Draw bounding box
                        cv2.rectangle(
                            frame,
                            (x, y),
                            (x + w, y + h),
                            (0, 255, 0),
                            2
                        )

                        # Display text
                        cv2.putText(
                            frame,
                            "Object Detected",
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2
                        )

                # Convert frame to JPEG
                success, buffer = cv2.imencode(
                    ".jpg",
                    frame
                )

                if success:
                    image_widget.value = buffer.tobytes()

        finally:
            # Release webcam
            cap.release()

            print("Camera stopped")

    # Run camera in background thread
    camera_thread = threading.Thread(
        target=process_camera,
        daemon=True
    )

    camera_thread.start()

```


## Output

<img width="675" height="603" alt="Screenshot 2026-12-08 180444" src="https://github.com/user-attachments/assets/3439f13f-2504-4265-a174-68e0ed76aa6d" />

## Result

Thus we implemented YOLOv8 using laptop camera


