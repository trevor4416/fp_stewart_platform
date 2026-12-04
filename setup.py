from setuptools import setup
from glob import glob

package_name = 'fp_stewart_platform'

# Create a mapping of other files to be copied in the src -> install
# build.  This is a list of tuples.  The first entry in the tuple is
# the install folder into which to place things.  The second entry is
# a list of files to place into that folder.
otherfiles = [
    ('share/' + package_name + '/launch', glob('launch/*')),
    ('share/' + package_name + '/urdf',   glob('urdf/*')),
    ('share/' + package_name + '/meshes', glob('meshes/*.stl')),
    ('share/' + package_name + '/rviz',   glob('rviz/*.rviz')),
]


setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    package_dir={package_name: 'src'},
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ]+otherfiles,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Trevor Yates',
    maintainer_email='trevorlyonyates@gmail.com',
    description='Stewart platform final project',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'trajectory = fp_stewart_platform.trajectory:main',
            'euler_trajectory = fp_stewart_platform.euler_trajectory:main',
            'ball_bouncing = fp_stewart_platform.ball_bouncing:main',
        ],
    },
)
