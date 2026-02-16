from glob import glob

from setuptools import find_packages, setup

package_name = "drone_ai_stack"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*.yaml")),
        (f"share/{package_name}/worlds", glob("worlds/*")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="Ankur Shah",
    maintainer_email="ankur@example.com",
    description="ROS2 AI drone simulation nodes",
    license="MIT",
    entry_points={
        "console_scripts": [
            "policy_controller = drone_ai_stack.policy_controller:main",
            "mission_manager = drone_ai_stack.mission_manager:main",
            "airsim_bridge = drone_ai_stack.airsim_bridge:main",
        ]
    },
)
