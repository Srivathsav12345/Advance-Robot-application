#!/usr/bin/env python3
"""
YOLOv8 Pose Estimation ROS2 Node

- Subscribes to camera images
- Runs YOLOv8-Pose inference
- Publishes keypoint coordinates
- Uses compatible QoS for Gazebo / The Construct
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge

from ultralytics import YOLO
import cv2


class YoloPoseNode(Node):

    def __init__(self):
        super().__init__('yolo_pose_node')

        # -------------------------------
        # Load YOLOv8 Pose Model
        # -------------------------------
        self.get_logger().info("Loading YOLOv8-Pose model...")
        self.model = YOLO("yolov8n-pose.pt")
        self.get_logger().info("Model loaded successfully")

        # -------------------------------
        # CV Bridge
        # -------------------------------
        self.bridge = CvBridge()

        # -------------------------------
        # QoS Profile (CRITICAL FIX)
        # -------------------------------
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # -------------------------------
        # Subscriber: Camera Image
        # -------------------------------
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            qos_profile
        )

        # -------------------------------
        # Publisher: Pose Keypoints
        # -------------------------------
        self.publisher = self.create_publisher(
            Float32MultiArray,
            '/pose_estimation',
            10
        )

        self.get_logger().info("YOLO Pose ROS2 node started")


    def image_callback(self, msg):
        # Debug log to confirm callback execution
        self.get_logger().info("Image received")

        # Convert ROS image to OpenCV format
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        # Run YOLOv8 Pose inference
        results = self.model(frame, conf=0.5)

        # Check if keypoints are detected
        if results[0].keypoints is not None:
            keypoints = results[0].keypoints.xy.cpu().numpy()

            # Flatten keypoints for ROS message
            keypoint_msg = Float32MultiArray()
            keypoint_msg.data = keypoints.flatten().tolist()

            # Publish keypoints
            self.publisher.publish(keypoint_msg)

            # Optional visualisation (may not appear in browser-based ROS)
            annotated_frame = results[0].plot()
            cv2.imshow("YOLOv8 Pose (ROS2)", annotated_frame)
            cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = YoloPoseNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
