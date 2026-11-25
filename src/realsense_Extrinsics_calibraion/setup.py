from glob import glob
from setuptools import setup

name = 'realsense_Extrinsics_calibraion'

setup(
    name=name,
    version='1.0.0',
    packages=[name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml', 'README.md']),
        ('share/' + name + '/launch', glob('launch/*.launch.py')),
        ('share/' + name + '/rviz', glob('rviz/*.rviz')),
        ('share/' + name + '/config', glob('config/*.json')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Farhad',
    maintainer_email='farhad@example.com',
    description='Fixed-board RealSense extrinsic calibration and saved camera transform',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'board_tf = realsense_Extrinsics_calibraion.board_tf:main',
        'saved_extrinsics = realsense_Extrinsics_calibraion.saved_extrinsics:main',
    ]},
)
