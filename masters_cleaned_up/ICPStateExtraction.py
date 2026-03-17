import torch, json, cv2, sys, time, copy
import numpy as np
import open3d as o3d

from collections import defaultdict
from RealsenseCameraData import MultiRealSenseCameras
from CharucoCalibration import CharucoCalibrate
from utils import alignment, pixel_to_world

class ICPStateExtraction():
  def __init__(
    self,
    # finger_seg_config_file_path,
    # finger_keypoint_config_file_path,
    # seg_val_config_path,
    # keypoint_val_config_path,
    # finger_models_dir
  ):
    # # store paths/params only
    # with open(finger_seg_config_file_path) as f:
    #   self.finger_seg_config_file = json.load(f)
    # with open(finger_keypoint_config_file_path) as f:
    #   self.finger_keypoint_config_file = json.load(f)
    # self.seg_val_config_path = seg_val_config_path
    # self.keypoint_val_config_path = keypoint_val_config_path
    # self.finger_models_dir = finger_models_dir

    # initialized later
    self.cameras = None
    self.charuco = None
    self.transforms = None
    self.seg_cfg = None
    self.seg_merged_name = ""
    self.seg_metadata = None
    self.keypoints_cfg = None
    self.keypoint_merged_name = ""
    self.keypoints_metadata = None
    self.alignment_transforms = None
    self.aligned_pcd = None
    self.models = None
    
  def init_cameras(self):
    # init realsense obj
    self.cameras = MultiRealSenseCameras()
    self.cameras.initialise()
    
    # init charuco calibraton obj
    self.charuco = CharucoCalibrate(
      SQUARE_LENGTH=40,
      MARKER_LENGTH=20,
      SQUARES_VERTICALLY=7,
      SQUARES_HORIZONTALLY=10
    )
    
    self.transforms = self.getAvgDeviceRvecTvecs(10)
    all_device_pcds = self.getDevicePointclouds()
    self.alignment_transforms, self.aligned_pcd = getDeviceAlignmentTransformation(all_device_pcds)
    
  def initialise(self):
    """Initialize everything in order."""
    self.init_cameras()
    # self.init_segmentation()
    # self.init_keypoints()
    # self.init_models()
      
  def getAvgDeviceRvecTvecs(self, num_avg: int = 10):
    device_transforms = {}
    for _ in range(num_avg):
      for device in self.cameras.devices:
        color_image, depth_image, _, _ = device.getFrame()
        
        charuco_corners, charuco_corner_ids, _, _ = self.charuco.getCornersAndIds(color_image)
        
        rvec = np.empty(1)
        tvec = np.empty(1)
        _, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
          charuco_corners, charuco_corner_ids, self.charuco.BOARD, 
          device.camera_matrix, device.distortion_coeffs, rvec, tvec
        )
        
        device_info = device_transforms.get(device.serial, {})
        device_info.setdefault("rvec_accum", []).append(rvec)
        device_info.setdefault("tvec_accum", []).append(tvec)
        
        device_transforms[device.serial] = device_info
        
    for serial, data in device_transforms.items():
      rvec_avg = alignment.average_rvecs(data["rvec_accum"])
      tvec_avg = np.mean(np.stack(data["tvec_accum"], axis=0), axis=0)
      device_transforms[serial] = (rvec_avg, tvec_avg)
    
    return device_transforms

  def getDevicePointclouds(self, use_aligned : bool = False):
    device_pcds = {}
    voxel_size = 0.5
    
    for device in self.cameras.devices:
      color_image, depth_image, _, _ = device.getFrame()

      h, w = depth_image.shape
      xx, yy = np.meshgrid(np.arange(w), np.arange(h))
      depth = depth_image.flatten()

      # Filter out invalid depth
      valid = depth > 0
      xx = xx.flatten()[valid]
      yy = yy.flatten()[valid]
      depth = depth[valid]

      pixel_coords = np.stack([xx, yy], axis=1)
      rvec, tvec = self.transforms[device.serial]
      world_coords_curr = pixel_to_world.pixel_to_world(
        pixel_coords, depth,
        device.camera_matrix,
        rvec, tvec,
      )
      colors_curr = color_image[yy, xx][:, [2, 1, 0]].astype(np.float32) / 255.0
      
      if (
        use_aligned
        and self.alignment_transforms 
        and device.serial in self.alignment_transforms
      ):
        transform = self.alignment_transforms[device.serial]
        R = transform[:3, :3]
        t = transform[:3, 3]
        world_coords_seg = world_coords_seg @ R.T + t

      xyzrgb = np.column_stack((world_coords_curr, colors_curr))
      world_coords = alignment.FilterDistance(xyzrgb, [280, 350, 0])

      world_coords, colors = np.split(world_coords, [3], axis=1)

      curr_pcd = o3d.geometry.PointCloud()
      curr_pcd.points = o3d.utility.Vector3dVector(world_coords)
      curr_pcd.colors = o3d.utility.Vector3dVector(colors)

      pcd_down = curr_pcd.voxel_down_sample(voxel_size)

      device_pcds[device.serial] = pcd_down
    return device_pcds
  
def getDeviceAlignmentTransformation(device_pcds, with_color_icp: bool = False) -> dict:
  voxel_size = 0.01
  count = 1
  transforms = defaultdict()
  target_pcd = None
  cumulative_target = None
  cumulative_target_with_color_icp = None
  
  for serial, source_pcd in device_pcds.items():
    if count == 1:
      target_pcd = cumulative_target = cumulative_target_with_color_icp = source_pcd
      count += 1
      continue

    # Perform ICP registration
    icp_res = o3d.pipelines.registration.registration_icp(
      source_pcd, cumulative_target, 7,
      estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
      criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80)
    )
    transformed_source_pcd = copy.deepcopy(source_pcd)
    transformed_source_pcd.transform(icp_res.transformation)
    cumulative_target += transformed_source_pcd
    cumulative_target = cumulative_target.voxel_down_sample(voxel_size)

    transforms[serial] = icp_res.transformation

    if with_color_icp:
      cumulative_target_with_normals = copy.deepcopy(cumulative_target_with_color_icp)
      cumulative_target_with_normals.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
      )
      transformed_source_pcd_with_normals = copy.deepcopy(transformed_source_pcd)
      transformed_source_pcd_with_normals.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
      )

      color_icp_res = o3d.pipelines.registration.registration_colored_icp(
        transformed_source_pcd_with_normals, cumulative_target_with_normals,
        max_correspondence_distance=voxel_size,
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
          relative_fitness=1e-5,
          relative_rmse=1e-5,
          max_iteration=50
        )
      )
      transformed_source_pcd.transform(color_icp_res.transformation)
      cumulative_target_with_color_icp += transformed_source_pcd

      transforms[serial] = color_icp_res.transformation

    count += 1

  return transforms, cumulative_target_with_color_icp