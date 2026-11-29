import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    rviz_config = os.path.join(get_package_share_directory('object_detection'), 'rviz', 'object_detection_real.rviz')

    static_tf_node = Node(
        package='object_detection',
        executable='static_transform_publisher_real',
        name='static_transform_publisher_real_node',
        output='screen')

    object_detection_node = Node(
        package='object_detection',
        executable='object_detection_real',
        name='object_detection_real_node',
        output='screen')

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config],
        output='screen')

    return LaunchDescription([static_tf_node, object_detection_node, rviz_node])