"""Launch the USB cameras used for in-hand and third-person views."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _camera_node(name, device, image_topic, camera_info_topic, framerate):
    return Node(
        package="usb_cam",
        executable="usb_cam_node_exe",
        name=name,
        output="screen",
        parameters=[
            {
                "video_device": device,
                "pixel_format": "mjpeg2rgb",
                "image_width": 1280,
                "image_height": 720,
                "brightness": 128,
                "auto_exposure": 3,
                "focus_automatic_continuous": True,
                "framerate": ParameterValue(framerate, value_type=float),
                "ignore": ["exposure_auto"],
                "white_balance_automatic": True,
                "auto_exposure": 3,
            }
        ],
        remappings=[
            ("/image_raw", image_topic),
            ("/image_raw/compressed", f"{image_topic}/compressed"),
            ("/camera_info", camera_info_topic),
        ],
    )


def _launch_overview_camera(context, *args, **kwargs):
    device = context.launch_configurations.get("overview_device", "")
    if not device:
        return []

    return [
        _camera_node(
            "usb_cam_overview",
            device,
            "/overview_camera/image_raw",
            "/overview_camera/camera_info",
            LaunchConfiguration("framerate"),
        )
    ]


def generate_launch_description():
    in_hand_device = LaunchConfiguration("in_hand_device")
    third_person_device = LaunchConfiguration("third_person_device")
    framerate = LaunchConfiguration("framerate")

    return LaunchDescription(
        [
            DeclareLaunchArgument("in_hand_device", default_value="/dev/video1"),
            DeclareLaunchArgument("third_person_device", default_value="/dev/video3"),
            DeclareLaunchArgument("overview_device", default_value=""),
            DeclareLaunchArgument("framerate", default_value="20.0"),
            _camera_node(
                "usb_cam_in_hand",
                in_hand_device,
                "/in_hand_camera/image_raw",
                "/in_hand_camera/camera_info",
                framerate,
            ),
            _camera_node(
                "usb_cam_third_person",
                third_person_device,
                "/third_person_camera/image_raw",
                "/third_person_camera/camera_info",
                framerate,
            ),
            OpaqueFunction(function=_launch_overview_camera),
        ]
    )
