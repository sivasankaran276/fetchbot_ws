from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'fetchbot_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (
            os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*.launch.py')),
        ),
        (
            os.path.join('share', package_name, 'rviz'),
            glob(os.path.join('rviz', '*.rviz')),
        ),
        (
            os.path.join('share', package_name, 'models'),
            glob(os.path.join('models', '*.sdf')),
        ),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='FetchBot Maintainer',
    maintainer_email='maintainer@example.com',
    description='Launch files and RViz2 configuration for the Autonomous Frontier Fetch-Bot simulation.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [],
    },
)
