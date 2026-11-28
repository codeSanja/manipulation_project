import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
import pcl
import numpy as np
import tf2_ros
from tf2_ros import TransformException, ConnectivityException


class ObjectDetection(Node):
    def __init__(self) -> None:
        super().__init__('object_detection_node')
        self.pc_sub = self.create_subscription(
            PointCloud2,
            '/wrist_rgbd_depth_sensor/points',
            self.callback,
            10)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

    def callback(self, msg: PointCloud2) -> None:
        cloud = self.from_ros_msg(msg)
        if cloud is None:
            return
        filtered_cloud_plane = self.filter_cloud(cloud, max_x_dist=1.0, min_height=-0.02, max_height=0.0)
        if filtered_cloud_plane is None:
            return
        plane_indices, plane_coefficients, plane_cloud = self.extract_plane(filtered_cloud_plane)
        data = plane_cloud.to_array()
        self.get_logger().info(f"  plane min x y z: {np.min(data, axis=0)}")
        self.get_logger().info(f"  plane max x y z: {np.max(data, axis=0)}")

    def from_ros_msg(self, msg: PointCloud2):
        try:
            transform = self.tf_buffer.lookup_transform('base_link',
                                                        msg.header.frame_id,
                                                        rclpy.time.Time(),
                                                        timeout=rclpy.time.Duration(seconds=1.0))
            translation = np.array([transform.transform.translation.x,
                                    transform.transform.translation.y,
                                    transform.transform.translation.z])
            rotation_quaternion = np.array([transform.transform.rotation.x,
                                            transform.transform.rotation.y,
                                            transform.transform.rotation.z,
                                            transform.transform.rotation.w])
            rotation_matrix = self.quaternion_to_rotation_matrix(rotation_quaternion)

            point_step = msg.point_step
            num_points = len(msg.data) // point_step
            points = []
            for i in range(num_points):
                start_index = i * point_step
                x_bytes = msg.data[start_index:start_index + 4]
                y_bytes = msg.data[start_index + 4:start_index + 8]
                z_bytes = msg.data[start_index + 8:start_index + 12]
                x = np.frombuffer(x_bytes, dtype=np.float32)[0]
                y = np.frombuffer(y_bytes, dtype=np.float32)[0]
                z = np.frombuffer(z_bytes, dtype=np.float32)[0]
                point = np.array([x, y, z])
                rotated_point = np.dot(rotation_matrix, point)
                relative_point = rotated_point + translation
                points.append(relative_point)

            data = np.array(points, dtype=np.float32)
            assert data.shape[1] == 3, "Number of fields must be 3"
            cloud = pcl.PointCloud()
            cloud.from_array(data)
            return cloud
        except (TransformException, ConnectivityException) as e:
            self.get_logger().error(f"Transform lookup failed: {e}")
            return None
        except Exception as e:
            self.get_logger().error(f"Error in from_ros_msg: {e}")
            return None

    def quaternion_to_rotation_matrix(self, q: np.ndarray) -> np.ndarray:
        x, y, z, w = q
        rotation_matrix = np.array([[1 - 2*y**2 - 2*z**2, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
                                    [2*x*y + 2*z*w, 1 - 2*x**2 - 2*z**2, 2*y*z - 2*x*w],
                                    [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x**2 - 2*y**2]])
        return rotation_matrix

    def filter_cloud(self, cloud: pcl.PointCloud, max_x_dist: float, min_height: float, max_height: float):
        try:
            indices = []
            for i in range(cloud.size):
                point = cloud[i]
                if (point[0] <= max_x_dist) and (min_height <= point[2] <= max_height):
                    indices.append(i)
            filtered_cloud = cloud.extract(indices)
            return filtered_cloud
        except Exception as e:
            self.get_logger().error(f"Error in filter_cloud: {e}")
            return None

    def extract_plane(self, cloud: pcl.PointCloud):
        seg = cloud.make_segmenter()
        seg.set_model_type(pcl.SACMODEL_PLANE)
        seg.set_method_type(pcl.SAC_RANSAC)
        seg.set_distance_threshold(0.01)
        indices, coefficients = seg.segment()
        plane_cloud = cloud.extract(indices)
        self.get_logger().info(f"Number of inliers: {len(indices)}")
        self.get_logger().info(f"Plane coefficients: {coefficients}")
        return indices, coefficients, plane_cloud


def main(args=None) -> None:
    rclpy.init(args=args)
    object_detection = ObjectDetection()
    rclpy.spin(object_detection)
    rclpy.shutdown()


if __name__ == '__main__':
    main()