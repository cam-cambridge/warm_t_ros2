from setuptools import setup
import os
from glob import glob

package_name = 'gripper_closure'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='User',
    maintainer_email='user@todo.todo',
    description='Hand tracking and gripper control',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'hand_tracker = gripper_closure.hand_tracker:main',
            'gripper_controller = gripper_closure.gripper_controller:main',
        ],
    },
)
