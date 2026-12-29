# Object Detection & Image Analysis Pipeline

A computer vision pipeline combining **OpenCV** image preprocessing with a lightweight pre-trained **YOLOv8n** object detection model to detect, annotate, and log objects into a structured CSV report.

## What This Project Does
- **Image Preprocessing (`preprocessing_steps.png`):** Converts images to grayscale, applies Gaussian blur for noise reduction, and extracts edges using Canny edge detection.
- **Object Detection (`detected_output.jpg`):** Runs pre-trained **YOLOv8n** (`ultralytics`) with a 0.35 confidence threshold to draw bounding boxes and class labels.
- **Structured Logging (`detection_summary.csv`):** Uses **Pandas** to export detected object labels, counts, and confidence scores for downstream data analysis.

## Tools Used
- Python, OpenCV (`cv2`), NumPy, Pandas, Matplotlib, Ultralytics YOLOv8
