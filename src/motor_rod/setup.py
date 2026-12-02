from setuptools import find_packages, setup

package_name = 'motor_rod'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='winter_lab',
    maintainer_email='winter_lab@todo.todo',
    description='Motor + rod system identification in Isaac Sim: data collection over ROS 2.',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'data_collector = motor_rod.data_collection:main',
        ],
    },
)
