import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2


class ObjectDetection(Node):
    def __init__(self) -> None:
        super().__init__('object_detection_node')
        self.pc_sub = self.create_subscription(
            PointCloud2,
            '/wrist_rgbd_depth_sensor/points',
            self.callback,
            10)

    def callback(self, msg: PointCloud2) -> None:
        num_points = len(msg.data) // msg.point_step
        self.get_logger().info(f"Received {num_points} points in frame {msg.header.frame_id}")


def main(args=None) -> None:
    rclpy.init(args=args)
    object_detection = ObjectDetection()
    rclpy.spin(object_detection)
    rclpy.shutdown()


if __name__ == '__main__':
    main()