import cv2
from ICPStateExtraction import ICPStateExtraction as ICPSE
import open3d as o3d
import numpy as np

icpse = ICPSE("/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json")
icpse.initialise()

xyz, rgb = icpse.getAllDeviceSegmentXYZRGB()
xyz = np.vstack(xyz)
rgb = np.vstack(rgb)
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(xyz)
pcd.colors = o3d.utility.Vector3dVector(rgb)
voxel_size = 0.5
pcd = pcd.voxel_down_sample(voxel_size)
pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
all_items = [axis, pcd]
o3d.visualization.draw_geometries(all_items)

icpse.cameras.stopAllDevices()