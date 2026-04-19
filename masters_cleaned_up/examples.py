import cv2
import open3d as o3d
import numpy as np

from StateExtraction import StateExtraction as SE, PolynomialCurveStateExtraction as PCSE, ICPTransformStateExtraction as ICPTSE
from utils import curve

def main():
  options = [
    "point cloud",
    "tentacle example",
    "multi-finger example",
    "multi-finger segmentation and keypoint vis",
  ]
  display_message = "Select process to run:\n"
  for index, option in enumerate(options):
    display_message += f"[{index+1}] " + option + '\n'
  print(display_message)
  num = 1
  try:
    num = int(input(f"Enter option (1-{len(options)}): "))
    if not (num > 0 and num <= len(options)):
      print('error: only listed values will be accepted')
  except ValueError:
    print('invalid input')

  match num:
    case 1:
      se = SE("configs/tentacle/finger_whole_training_setup.json")
      se.initialise()
      
      axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
      all_items = [axis, se.aligned_pcd]
      o3d.visualization.draw_geometries(all_items)
      
      se.cameras.stopAllDevices()
    case 2:
      pcse = PCSE("configs/tentacle/finger_whole_training_setup.json")
      pcse.initialise()

      xyz, rgb = pcse.getAllDeviceSegmentXYZRGB()
      xyz = np.vstack(xyz)
      rgb = np.vstack(rgb)
      pcd = o3d.geometry.PointCloud()
      pcd.points = o3d.utility.Vector3dVector(xyz)
      pcd.colors = o3d.utility.Vector3dVector(rgb)
      voxel_size = 0.5
      pcd = pcd.voxel_down_sample(voxel_size)
      pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

      all_medial_xyz, medial_xyz_obj = pcse.getTentacleMedialXYZ(use_longest_path=True)
      all_medial_curves = pcse.fitMedialAxisToCurve(medial_xyz_obj)

      curve_meshs_array = []
      count = 0
      for serial, curve_data in all_medial_curves.items():
        curve_points, coeffs = curve_data
        
        color = [0, 0, 0]
        color[count] = 1
        curve_color = o3d.utility.Vector3dVector([color for _ in range(len(curve_points))])
        curve_meshs = curve.draw_spheres(curve_points, curve_color, show=False, radius=1)
        
        curve_meshs_array += curve_meshs
        
        count += 1

      axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
      all_items = [axis, pcd] + curve_meshs_array
      o3d.visualization.draw_geometries(all_items)

      pcse.cameras.stopAllDevices()
    
    case 3:
      icptse = ICPTSE(
        seg_config_file_path="configs/multifinger/fingers_whole/finger_whole_training_setup.json",
        keypoint_config_file_path="configs/multifinger/fingers_axis/finger_keypoint_axis_training_setup.json",
        models_dir="assets/fingers_ply",
      )
      icptse.initialise()
      
      print(icptse.cameras.devices)
      
      xyz, rgb, _ = icptse.getAllDeviceSegmentXYZRGB(min_detected_classes_num=3)
      xyz = np.vstack(xyz)
      rgb = np.vstack(rgb)
      pcd = o3d.geometry.PointCloud()
      pcd.points = o3d.utility.Vector3dVector(xyz)
      pcd.colors = o3d.utility.Vector3dVector(rgb)
      voxel_size = 0.5
      pcd = pcd.voxel_down_sample(voxel_size)
      pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)
      
      icptse.getAllDeviceMultifingerKeypoints()
      
      axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
      all_items = [axis, pcd]
      o3d.visualization.draw_geometries(all_items)
      
    case 4:
      icptse = ICPTSE(
        seg_config_file_path="configs/multifinger/fingers_whole/finger_whole_training_setup.json",
        keypoint_config_file_path="configs/multifinger/fingers_axis/finger_keypoint_axis_training_setup.json",
        models_dir="assets/fingers_ply",
      )
      icptse.initialise()
      
      icptse.vis_detection()

if __name__ == "__main__":
  main()
