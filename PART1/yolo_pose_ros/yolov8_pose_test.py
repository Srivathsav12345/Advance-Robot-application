"""
Part 1: Understanding Keypoint Pose Estimation using YOLOv8-Pose

This script:
- Loads a pre-trained YOLOv8-Pose model
- Runs pose estimation on a sample image
- Visualises detected keypoints and skeleton
- Prints raw keypoint coordinates for interpretation

Dataset: COCO Keypoints
Model: YOLOv8n-Pose
"""

from ultralytics import YOLO
import cv2


def main():
    
    # 1. Load YOLOv8 Pose Estimation Model
    print("[INFO] Loading YOLOv8-Pose model...")
    model = YOLO("yolov8n-pose.pt")
    print("[INFO] Model loaded successfully")

    # 2. Input Image (ensure a human is visible)
    image_path = "person.jpg"   
    print(f"[INFO] Running inference on image: {image_path}")

    # 3. Run Pose Estimation
    results = model(image_path, conf=0.5)

    # 4. Visualise Pose & Keypoints
    annotated_frame = results[0].plot()

    cv2.imshow("YOLOv8 Pose Estimation - Part 1", annotated_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 5. Extract and Print Keypoint Data
    for idx, result in enumerate(results):
        if result.keypoints is not None:
            keypoints = result.keypoints.xy  
            print(f"\n[INFO] Detected Person {idx + 1}")
            print("Keypoints shape:", keypoints.shape)
            print("Keypoint coordinates (x, y):")
            print(keypoints)
        else:
            print("[WARNING] No keypoints detected")


if __name__ == "__main__":
    main()
