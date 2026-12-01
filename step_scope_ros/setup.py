from setuptools import find_packages, setup
from glob import glob

package_name = 'step_scope_ros'

setup(
    name=package_name,
    version='0.2.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/graphics', glob('graphics/*.png')),
        ('share/' + package_name + '/graphics/GaitPhases', glob('graphics/GaitPhases/*.png')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Mohamed Eyad',
    maintainer_email='mooeyad@gmail.com',
    description='ROS 2 driver, gait analysis and GUI for the Step-Scope smart insole',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
    'insole_driver = step_scope_ros.insole_driver:main',
    'gait_analyzer = step_scope_ros.gait_analyzer:main',
    'gui = step_scope_ros.gui:main',
    ],
    },
)
