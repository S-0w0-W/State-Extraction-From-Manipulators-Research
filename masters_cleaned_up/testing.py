import cv2
from RealsenseCameraData import MultiRealSenseCameras
from CharucoCalibration import CharucoCalibrate
from ICPStateExtraction import ICPStateExtraction as ICPSE
import open3d as o3d

icpse = ICPSE()
icpse.initialise()

axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
all_items = [axis, icpse.aligned_pcd]
o3d.visualization.draw_geometries(all_items)

icpse.cameras.stopAllDevices()