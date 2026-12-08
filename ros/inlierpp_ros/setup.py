from glob import glob

from setuptools import setup

package_name = "inlierpp_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*.yaml")),
        (f"share/{package_name}/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Nikolaos Stathoulopoulos",
    maintainer_email="niksta@ltu.se",
    description="ROS 2 node of InLiER++: one robot's keyframes, loop closures and uplink messages.",
    license="MIT",
    entry_points={"console_scripts": [f"inlierpp_node = {package_name}.node:main"]},
)
