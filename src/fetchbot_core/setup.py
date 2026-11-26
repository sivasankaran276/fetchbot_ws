from setuptools import find_packages, setup

package_name = 'fetchbot_core'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='FetchBot Maintainer',
    maintainer_email='maintainer@example.com',
    description='Core frontier exploration and mission control package for the Autonomous Frontier Fetch-Bot.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'frontier_detector = fetchbot_core.frontier_detector:main',
            'mission_bt = fetchbot_core.mission_bt:main',
            'target_detector = fetchbot_core.target_detector:main',
        ],
    },
)
