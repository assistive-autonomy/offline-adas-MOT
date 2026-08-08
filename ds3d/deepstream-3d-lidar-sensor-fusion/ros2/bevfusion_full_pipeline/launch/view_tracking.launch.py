"""Play a completed tracking bag and open its RViz tracking view."""

import math
from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    LogInfo,
    OpaqueFunction,
    TimerAction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


VISUALIZATION_TOPICS = (
    "/tf",
    "/tf_static",
    "/path",
    "/sensor/lidar/top/points",
    "/sensor/lidar/front/points",
    "/sensor/lidar/left/points",
    "/sensor/lidar/right/points",
    "/cloud_registered",
    "/bevfusion/tracks",
    "/bevfusion/detections",
    "/bevfusion/cameras/fsp_l/detections/compressed",
    "/bevfusion/cameras/rspf_l/detections/compressed",
    "/bevfusion/cameras/lspf_r/detections/compressed",
    "/bevfusion/cameras/rsp_l/detections/compressed",
    "/bevfusion/cameras/lspr_l/detections/compressed",
    "/bevfusion/cameras/rspr_r/detections/compressed",
)


def _parse_bool(value: str, argument_name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise RuntimeError(
        f"{argument_name} must be true or false, received {value!r}"
    )


def _launch_setup(context):
    bag = Path(LaunchConfiguration("bag").perform(context)).expanduser()
    if not bag.is_absolute():
        raise RuntimeError(f"bag must be an absolute path: {bag}")
    if not bag.exists():
        raise RuntimeError(f"bag does not exist: {bag}")

    rate_text = LaunchConfiguration("rate").perform(context)
    try:
        rate = float(rate_text)
    except ValueError as exc:
        raise RuntimeError(f"rate must be numeric, received {rate_text!r}") from exc
    if rate <= 0.0:
        raise RuntimeError(f"rate must be positive, received {rate_text!r}")

    loop = _parse_bool(
        LaunchConfiguration("loop").perform(context),
        "loop",
    )
    start_paused = _parse_bool(
        LaunchConfiguration("start_paused").perform(context),
        "start_paused",
    )
    keyboard_controls = _parse_bool(
        LaunchConfiguration("keyboard_controls").perform(context),
        "keyboard_controls",
    )
    visualization_only = _parse_bool(
        LaunchConfiguration("visualization_only").perform(context),
        "visualization_only",
    )
    ego_text = LaunchConfiguration("ego").perform(context)
    try:
        ego = int(ego_text)
    except ValueError as exc:
        raise RuntimeError(
            f"ego must be an integer track number, received {ego_text!r}"
        ) from exc
    if ego < 0:
        raise RuntimeError(
            f"ego must be zero or a positive track number, received {ego_text!r}"
        )
    marker_delay_text = LaunchConfiguration("marker_delay_ms").perform(context)
    try:
        marker_delay_ms = float(marker_delay_text)
    except ValueError as exc:
        raise RuntimeError(
            "marker_delay_ms must be numeric, "
            f"received {marker_delay_text!r}"
        ) from exc
    if not math.isfinite(marker_delay_ms) or marker_delay_ms < 0.0:
        raise RuntimeError(
            "marker_delay_ms must be finite and non-negative, "
            f"received {marker_delay_text!r}"
        )
    right_offset_text = LaunchConfiguration(
        "right_lidar_stamp_offset_ms"
    ).perform(context)
    try:
        right_lidar_stamp_offset_ms = float(right_offset_text)
    except ValueError as exc:
        raise RuntimeError(
            "right_lidar_stamp_offset_ms must be numeric, "
            f"received {right_offset_text!r}"
        ) from exc
    if (
        not math.isfinite(right_lidar_stamp_offset_ms)
        or right_lidar_stamp_offset_ms < 0.0
    ):
        raise RuntimeError(
            "right_lidar_stamp_offset_ms must be finite and non-negative, "
            f"received {right_offset_text!r}"
        )

    share = Path(get_package_share_directory("bevfusion_full_pipeline"))
    qos = share / "config" / "tracking_rviz_playback_qos.yaml"
    rviz = share / "rviz" / "bevfusion_tracking.rviz"
    camera_rviz = share / "rviz" / "bevfusion_camera_mosaic.rviz"

    play_command = [
        "ros2",
        "bag",
        "play",
        str(bag),
        "--clock",
        "--rate",
        rate_text,
        "--delay",
        "0.5",
        "--qos-profile-overrides-path",
        str(qos),
    ]
    if loop:
        play_command.append("--loop")
    if start_paused:
        play_command.append("--start-paused")

    actions = []
    interactive_keyboard = keyboard_controls and sys.stdin.isatty()
    if not interactive_keyboard:
        play_command.append("--disable-keyboard-controls")
    if visualization_only:
        play_command.extend(("--topics", *VISUALIZATION_TOPICS))
        actions.append(
            LogInfo(
                msg=(
                    "Playing only the topics used by the tracking and camera "
                    "RViz views to avoid unrelated bag I/O."
                )
            )
        )

    if interactive_keyboard:
        # launch normally gives child processes a pipe instead of the user's
        # terminal. Reconnect only rosbag's stdin to the controlling terminal
        # so its native single-key controls (Space, arrows) remain available.
        player_command = [
            "bash",
            "-c",
            'exec "$@" </dev/tty',
            "bevfusion-bag-player",
            *play_command,
        ]
        actions.append(
            LogInfo(
                msg=(
                    "Rosbag keyboard controls enabled in this terminal: "
                    "Space pauses/resumes playback."
                )
            )
        )
    else:
        player_command = play_command
        if keyboard_controls:
            actions.append(
                LogInfo(
                    msg=(
                        "No interactive terminal is available; rosbag "
                        "keyboard controls are disabled."
                    )
                )
            )

    camera_mosaic = Node(
        package="bevfusion_full_pipeline",
        executable="camera_detection_mosaic",
        name="bevfusion_camera_detection_mosaic",
        output="screen",
    )
    tracking_filter = Node(
        package="bevfusion_full_pipeline",
        executable="filter_track_visualization",
        name="bevfusion_track_visualization_filter",
        parameters=[
            {
                "ego": ego,
                "marker_delay_ms": marker_delay_ms,
            }
        ],
        output="screen",
    )
    lidar_deskew = Node(
        package="bevfusion_full_pipeline",
        executable="deskew_lidar_visualization",
        name="bevfusion_lidar_deskew_visualizer",
        parameters=[{"bag": str(bag.resolve())}],
        output="screen",
    )
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz_tracking",
        arguments=["-d", str(rviz)],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )
    camera_rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz_camera_mosaic",
        arguments=["-d", str(camera_rviz)],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )
    actions.extend(
        [
            camera_mosaic,
            tracking_filter,
            lidar_deskew,
            rviz_node,
            camera_rviz_node,
            TimerAction(
                period=1.0,
                actions=[
                    ExecuteProcess(cmd=player_command, output="screen"),
                ],
            ),
        ]
    )
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "bag",
                description="Absolute path to the completed *_bev_tracked bag",
            ),
            DeclareLaunchArgument(
                "rate",
                default_value="1.0",
                description="Rosbag playback rate",
            ),
            DeclareLaunchArgument(
                "loop",
                default_value="true",
                description="Repeat the short bag so every track can be inspected",
            ),
            DeclareLaunchArgument(
                "start_paused",
                default_value="false",
                description="Start rosbag playback paused",
            ),
            DeclareLaunchArgument(
                "keyboard_controls",
                default_value="true",
                description=(
                    "Enable Space pause/resume in the terminal running this launch"
                ),
            ),
            DeclareLaunchArgument(
                "ego",
                default_value="0",
                description=(
                    "Track number to hide completely in RViz; zero disables filtering"
                ),
            ),
            DeclareLaunchArgument(
                "marker_delay_ms",
                default_value="50.0",
                description=(
                    "Wall-time marker delay used to align tracks with point-cloud "
                    "rendering"
                ),
            ),
            DeclareLaunchArgument(
                "visualization_only",
                default_value="true",
                description=(
                    "Play only topics used by the two RViz views for smoother playback"
                ),
            ),
            DeclareLaunchArgument(
                "right_lidar_stamp_offset_ms",
                default_value="10.0",
                description=(
                    "Deprecated compatibility option; per-point LiDAR deskewing "
                    "supersedes this rigid timestamp correction"
                ),
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
