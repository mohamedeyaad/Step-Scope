from setuptools import find_packages, setup
from glob import glob

package_name = 'step_scope_ros'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Mohamed Eyad',
    maintainer_email='mooeyad@gmail.com',
    description='TODO: Package description',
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
    ],
    },
)
