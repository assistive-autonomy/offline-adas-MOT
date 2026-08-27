from setuptools import find_packages, setup


package_name = "bevfusion_pipeline_runner"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md"]),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    test_suite="test",
    zip_safe=True,
    maintainer="Farhad",
    maintainer_email="farhad@example.com",
    description="One-command offline BEVFusion rosbag pipeline",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "filter_detection_overlaps = bevfusion_pipeline_runner.filter_detection_overlaps:main",
            "run_pipeline = bevfusion_pipeline_runner.pipeline:main",
        ],
    },
)
