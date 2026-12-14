from glob import glob
from setuptools import setup

package_name = 'husky_isaac_bridge'
setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    tests_require=['pytest'],
    entry_points={'console_scripts': ['isaac_to_livox = husky_isaac_bridge.isaac_to_livox:main',
                                    'base_controller = husky_isaac_bridge.base_controller:main',
                                    'depth_to_points = husky_isaac_bridge.depth_to_points:main',
                                    'ground_relative_cloud = husky_isaac_bridge.ground_relative_cloud:main',
                                    'mask_overlay = husky_isaac_bridge.mask_overlay:main']},
)
