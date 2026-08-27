from setuptools import find_packages, setup


package_name = "bevfusion_bag_converter"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/" + package_name + "/config",
            ["config/bevfusion_rviz_playback_qos.yaml"],
        ),
        (
            "share/" + package_name + "/rviz",
            ["rviz/bevfusion_map.rviz"],
        ),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    test_suite="test",
    zip_safe=True,
    maintainer="Farhad",
    maintainer_email="farhad@example.com",
    description="Offline ROS 2 MCAP to NVIDIA DeepStream BEVFusion converter",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "convert_bag = bevfusion_bag_converter.converter_node:main",
            "annotate_bag = bevfusion_bag_converter.annotator_node:main",
            "export_detections = bevfusion_bag_converter.detection_exporter_node:main",
            "filter_ego_detection = bevfusion_bag_converter.filter_ego_detection:main",
        ],
    },
)
