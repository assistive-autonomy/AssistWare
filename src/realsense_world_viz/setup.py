from glob import glob
from setuptools import setup

name = 'realsense_world_viz'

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
    description='RealSense point cloud, tabletop auto calibration and RViz2 in world coordinates',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'auto_table_tf = realsense_world_viz.auto_table_tf:main',
        'cloud_monitor = realsense_world_viz.monitor:main',
        'board_tf = realsense_world_viz.board_tf:main',
    ]},
)
