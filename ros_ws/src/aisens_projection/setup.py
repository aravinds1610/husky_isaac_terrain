from glob import glob
import os

from setuptools import setup

package_name = 'aisens_projection'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    tests_require=['pytest'],
    zip_safe=True,
    maintainer='Aravind Suresh',
    maintainer_email='aravind162000@gmail.com',
    description='Segmentation mask + depth -> PointCloud2 for the Nav2 costmap.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'semantic_projection = aisens_projection.projection_node:main',
        ],
    },
)
