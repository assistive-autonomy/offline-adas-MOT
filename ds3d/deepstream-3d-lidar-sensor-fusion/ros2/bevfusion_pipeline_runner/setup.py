from setuptools import find_packages, setup


package_name = "bevfusion_pipeline_runner"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Farhad",
    maintainer_email="farhad@example.com",
    description="One-command offline BEVFusion rosbag pipeline",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "run_pipeline = bevfusion_pipeline_runner.pipeline:main",
        ],
    },
)
