from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'husky_bringup'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Install launch files
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        # Install config files (YAML params + the Livox network JSON)
        (os.path.join('share', package_name, 'config'),
         glob('config/*.yaml') + glob('config/*.json')),
        # udev rule for the motor controller's serial cable (/dev/prolific)
        (os.path.join('share', package_name, 'udev'), glob('udev/*.rules')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Aravind Suresh',
    maintainer_email='aravind162000@gmail.com',
    description='Real-robot Husky bringup: teleop, twist_mux and the sensor array.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'lio_base_odom = husky_bringup.lio_base_odom:main',
        ],
    },
)
