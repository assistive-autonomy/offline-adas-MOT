from setuptools import find_packages, setup


package_name = "bevfusion_full_pipeline"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md"]),
        ("share/" + package_name + "/launch", ["launch/view_tracking.launch.py"]),
        (
            "share/" + package_name + "/config",
            ["config/tracking_rviz_playback_qos.yaml"],
        ),
        (
            "share/" + package_name + "/rviz",
            [
                "rviz/bevfusion_tracking.rviz",
                "rviz/bevfusion_camera_mosaic.rviz",
            ],
        ),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="Farhad",
    maintainer_email="farhad@example.com",
    description="Complete offline BEVFusion detection and 3D tracking bag pipeline",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "camera_detection_mosaic = "
            "bevfusion_full_pipeline.camera_mosaic:main",
            "filter_track_visualization = "
            "bevfusion_full_pipeline.track_visualization_filter:main",
            "deskew_lidar_visualization = "
            "bevfusion_full_pipeline.lidar_deskew_visualizer:main",
            "write_tracking_bag = "
            "bevfusion_full_pipeline.tracking_bag_writer:main",
        ],
    },
)
