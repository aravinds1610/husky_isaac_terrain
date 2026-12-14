import glob
import os

from setuptools import find_packages, setup

package_name = 'aisens_inference'


def core_files():
    """The model code, installed as data: fusion_node imports it from core_path."""
    files = {}
    for path in glob.glob('core/**/*.py', recursive=True):
        files.setdefault(os.path.dirname(path), []).append(path)
    return [(os.path.join('share', package_name, d), f) for d, f in files.items()]


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test', 'core', 'core.*']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/fusion_node.launch.py']),
    ] + core_files(),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='robot',
    maintainer_email='patrick.ziegler@faps.fau.de',
    description='Camera + radar + LiDAR fusion (model D) drivable-ground mask.',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': ['fusion_node = aisens_inference.fusion_node:main'],
    },
)
