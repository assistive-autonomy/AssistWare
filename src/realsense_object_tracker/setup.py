from glob import glob
from pathlib import Path
from setuptools import setup
name = 'realsense_object_tracker'
setup(name=name, version='0.1.0', packages=[name],
      data_files=[('share/ament_index/resource_index/packages', ['resource/'+name]),
                  ('share/'+name, ['package.xml', 'README.md']),
                  *[('share/'+name+'/'+folder, [p for p in glob(folder+'/*') if Path(p).is_file()]) for folder in ('launch', 'config', 'rviz', 'scripts')]],
      install_requires=['setuptools'], zip_safe=True, maintainer='Farhad',
      maintainer_email='farhad@example.com', description='CUDA mask-based RGB-D world tracking',
      license='Apache-2.0', entry_points={'console_scripts': ['tracker = realsense_object_tracker.node:main']})
