import torch, numpy as np, json, cv2, sys, time
import open3d as o3d
from collections import defaultdict
import copy

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import transforms as T
from functools import reduce

sys.path.insert(0, '/home/anyone/Documents/masters')
from realsense_camera_d400s.charuco_calibration import CharucoCalibrate as cc
from realsense_camera_d400s.camera_data import RealSenseCameraData as RS
from object_detection.utils import pixel_to_world as p2w
from object_detection.utils import helper as helpers
from object_detection.utils import alignment as alignment

class FourFingerJointsTransform():
  def __init__(
    self,
    finger_seg_config_file_path,
    finger_keypoint_config_file_path,
    seg_val_config_path,
    keypoint_val_config_path,
    finger_models_dir
  ):
    # store paths/params only
    with open(finger_seg_config_file_path) as f:
      self.finger_seg_config_file = json.load(f)
    with open(finger_keypoint_config_file_path) as f:
      self.finger_keypoint_config_file = json.load(f)
    self.seg_val_config_path = seg_val_config_path
    self.keypoint_val_config_path = keypoint_val_config_path
    self.finger_models_dir = finger_models_dir

    # initialized later
    self.realsense = None
    self.charuco = None
    self.transforms = None
    self.seg_cfg = None
    self.seg_merged_name = ""
    self.seg_metadata = None
    self.keypoints_cfg = None
    self.keypoint_merged_name = ""
    self.keypoints_metadata = None
    self.device_pcds = None
    self.alignment_transforms = None
    self.models = None

  def init_cameras(self):
    print("Initializing cameras...")
    self.realsense = RS()
    self.realsense.start_all_pipelines()
    print(f"Started {len(self.realsense.devices)} camera pipelines")
    self.charuco = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)
    print("Calculating camera transforms...")
    self.transforms = GetAvgDeviceRvecTvecs(self.realsense, self.charuco)
    print("Camera initialization complete")

  def init_segmentation(self):
    dataset_names = [d["name"] for d in self.finger_seg_config_file["datasets"]]
    seg_merged_name = "+".join(dataset_names)

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
      "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.merge_from_file(self.seg_val_config_path)

    MetadataCatalog.get(seg_merged_name).thing_classes = self.finger_seg_config_file["finger_colors"]
    self.seg_cfg = cfg
    self.seg_metadata = MetadataCatalog.get(seg_merged_name)
    self.seg_merged_name = seg_merged_name

  def init_keypoints(self):
    dataset_names = [d["name"] for d in self.finger_keypoint_config_file["datasets"]]
    keypoint_merged_name = "+".join(dataset_names)

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
      "COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
    cfg.merge_from_file(self.keypoint_val_config_path)

    MetadataCatalog.get(keypoint_merged_name).keypoint_names = self.finger_keypoint_config_file["keypoint_names"]
    MetadataCatalog.get(keypoint_merged_name).keypoint_flip_map = [tuple(self.finger_keypoint_config_file["keypoint_flip_map"])]
    MetadataCatalog.get(keypoint_merged_name).thing_classes = self.finger_keypoint_config_file["thing_classes"]

    self.keypoints_cfg = cfg
    self.keypoints_metadata = MetadataCatalog.get(keypoint_merged_name)
    self.keypoint_merged_name = keypoint_merged_name

  def init_pointclouds(self):
    self.device_pcds = getDevicePointclouds(self.realsense, self.transforms)
    self.alignment_transforms = getDeviceAlignmentTransformation(self.device_pcds)

  def init_models(self):
    models = alignment.GetFingerModelsFromDir(self.finger_models_dir, 10, True, True)
    origin = [0, 0, 0]
    for model_obj in models:
      model = model_obj['model']
      color, part = model_obj['path']
      if color in ['blue', 'yellow']:
        R = model.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
        model.rotate(R, center=origin)
    self.models = models

  def initialize(self):
    """Initialize everything in order."""
    self.init_cameras()
    self.init_segmentation()
    self.init_keypoints()
    self.init_pointclouds()
    self.init_models()
  
  def get_joint_transforms(self):
    print("start")
    start_time = time.time()
    
    # Get accumulated pointcloud from all devices
    xyz, rgb, device_masks = getInstanceSegmentedPointCloud(
      self.realsense,
      self.transforms,
      self.seg_cfg,
      self.seg_merged_name,
      2,  # num_views = 1
      self.alignment_transforms,
      True
    )

    # Create pointcloud obj for visualising with open3d 
    xyz = np.vstack(xyz)
    rgb = np.vstack(rgb)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    voxel_size = 0.5
    pcd = pcd.voxel_down_sample(voxel_size)
    pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

    # Get finger segment keypoints
    finger_axis = defaultdict(lambda: defaultdict(list))

    # Get all 6 expected segments with timeout protection
    max_attempts = 10  # Prevent infinite loop
    attempt = 0
    
    found_count = 0
    while found_count < 6 and attempt < max_attempts:
      attempt += 1
      all_frames = self.realsense.get_frames()

      found_count = 0
      for serial, frame in all_frames.items():
        valid_mask_colors = []

        # Only 2 cameras will be used for keypoints
        if serial == '211422061480':
          valid_mask_colors = ['blue', 'gray']
        elif serial == '211422062075':
          valid_mask_colors = ['yellow', 'red']
        else:
          continue
          
        part_list, detected = getJointAxisKeypoints(
          self.keypoints_cfg,
          frame,
          self.keypoint_merged_name,
          self.realsense,
          serial,
          self.finger_keypoint_config_file["axis_dimensions"],
          self.transforms
        )
        
        # Filter parts into their respective colors/segmentation classes
        for part in part_list:
          for color, mask in device_masks[serial].items():
            keypoint_x, keypoint_y = part['center_pixel_coord'][0], part['center_pixel_coord'][1]
            if helpers.has_overlap(mask, keypoint_x, keypoint_y, 5) and (color.lower() in valid_mask_colors):
              finger_axis[color.lower()][part["name"]].append(part)
              found_count += 1
    
    if found_count < 6:
      print(f"Warning: Only found {found_count}/6 segments after {attempt} attempts")

    # Prepare ICP pairs and process sequentially
    aligned_models = []
    transforms_list = []
    joint_path_list = []
    
    for model_obj in self.models:
      color, part = model_obj['path']
      if not (finger_axis[color] and finger_axis[color][part]): 
        print(f"Skipping {color}/{part} - not detected in keypoints")
        continue
      center_point = finger_axis[color][part][0]['keypoints']['center'][0]
      if color in ["blue", "gray"]:
        center_point = tuple(p + t for p, t in zip(center_point, (15, 15, 0)))
      else:
        center_point = tuple(p + t for p, t in zip(center_point, (-15, -15, 0)))
      
      # Process ICP sequentially - use deep copy of model to avoid mutation
      model_copy = copy.deepcopy(model_obj['model'])
      
      transform, aligned_model, path = alignment.joint_icp_alignment(
        model_copy, pcd, model_obj['path'], center_point
      )
      transforms_list.append(transform)
      aligned_models.append(aligned_model)
      joint_path_list.append(path)

    end_time = time.time()
    duration = end_time - start_time
    print(f"capture + align duration: {duration:.2f}s")
    print(f"Successfully aligned {len(transforms_list)} finger segments")

    return transforms_list, aligned_models, pcd, joint_path_list
  
  def get_joint_transforms_compare(self):
    print("start")
    start_time = time.time()
    
    # Get accumulated pointcloud from all devices
    xyz, rgb, device_masks = getInstanceSegmentedPointCloud(
      self.realsense,
      self.transforms,
      self.seg_cfg,
      self.seg_merged_name,
      2,  # num_views = 1
      self.alignment_transforms,
      True
    )

    # Create pointcloud obj for visualising with open3d 
    xyz = np.vstack(xyz)
    rgb = np.vstack(rgb)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    voxel_size = 0.5
    pcd = pcd.voxel_down_sample(voxel_size)
    pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

    # Get finger segment keypoints
    finger_axis = defaultdict(lambda: defaultdict(list))

    # Get all 6 expected segments with timeout protection
    max_attempts = 10  # Prevent infinite loop
    attempt = 0
    
    found_count = 0
    while found_count < 6 and attempt < max_attempts:
      attempt += 1
      all_frames = self.realsense.get_frames()

      found_count = 0
      for serial, frame in all_frames.items():
        valid_mask_colors = []

        # Only 2 cameras will be used for keypoints
        if serial == '211422061480':
          valid_mask_colors = ['blue', 'gray']
        elif serial == '211422062075':
          valid_mask_colors = ['yellow', 'red']
        else:
          continue
          
        part_list, detected = getJointAxisKeypoints(
          self.keypoints_cfg,
          frame,
          self.keypoint_merged_name,
          self.realsense,
          serial,
          self.finger_keypoint_config_file["axis_dimensions"],
          self.transforms
        )
        
        # Filter parts into their respective colors/segmentation classes
        for part in part_list:
          for color, mask in device_masks[serial].items():
            keypoint_x, keypoint_y = part['center_pixel_coord'][0], part['center_pixel_coord'][1]
            if helpers.has_overlap(mask, keypoint_x, keypoint_y, 5) and (color.lower() in valid_mask_colors):
              finger_axis[color.lower()][part["name"]].append(part)
              found_count += 1
    
    if found_count < 6:
      print(f"Warning: Only found {found_count}/6 segments after {attempt} attempts")

    init_res = {}
        
    hardcoded_init_res = []
    hardcoded_rmse = defaultdict(lambda:defaultdict())
    for model_obj in self.models:
      color, part = model_obj['path']
      model_copy = copy.deepcopy(model_obj['model'])
      transform = np.eye(4)
      
      match color:
        case 'blue':
          transform  = alignment.create_transformation_matrix(
            translation=[150, 120, -120]
          )
        case 'yellow':
          transform  = alignment.create_transformation_matrix(
            translation=[150, 280, -120]
          )
        case 'gray':
          transform  = alignment.create_transformation_matrix(
            translation=[60, 200, -120]
          )
        case 'red':
          transform  = alignment.create_transformation_matrix(
            translation=[220, 200, -120]
          )

      model_copy.transform(transform)
      transform, aligned_model, rmse = alignment.align_model_to_pointcloud_icp_sel(model_copy, pcd)
      
      hardcoded_rmse[color][part] = rmse
      hardcoded_init_res.append([model_obj['path'], transform, aligned_model])
    
    init_res["hardcoded_init"] = [hardcoded_init_res, hardcoded_rmse]
    # axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
    # all_items = aligned_models_hardcoded + [pcd, axis]
    # o3d.visualization.draw_geometries(all_items)
    
    keypoint_init_res = []
    keypoint_rmse = defaultdict(lambda:defaultdict())
    for model_obj in self.models:
      color, part = model_obj['path']
      if not (finger_axis[color] and finger_axis[color][part]): 
        print(f"Skipping {color}/{part} - not detected in keypoints")
        continue
      center_point = finger_axis[color][part][0]['keypoints']['center'][0]
      if color in ["blue", "gray"]:
        center_point = tuple(p + t for p, t in zip(center_point, (15, 15, 0)))
      else:
        center_point = tuple(p + t for p, t in zip(center_point, (-15, -15, 0)))
      
      # Process ICP sequentially - use deep copy of model to avoid mutation
      model_copy = copy.deepcopy(model_obj['model'])
      
      transform, aligned_model, rmse = alignment.align_model_to_pointcloud_icp_sel(model_copy, pcd, initial_translate=center_point)
      keypoint_rmse[color][part] = rmse
      keypoint_init_res.append([model_obj['path'], transform, aligned_model])
      
    init_res["keypoint_init"] = [keypoint_init_res, keypoint_rmse]
    # axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
    # all_items = aligned_models + [pcd, axis]
    # o3d.visualization.draw_geometries(all_items)
    
    return init_res, pcd


def GetAvgDeviceRvecTvecs(realsense_obj, charuco_obj, num_avg: int = 10):
  device_transforms = {}
  print(f"Averaging transforms over {num_avg} samples...")
  for i in range(num_avg):
    if i % 2 == 0:
      print(f"  Sample {i+1}/{num_avg}")
    
    # Add small delay between captures to avoid camera conflicts
    time.sleep(0.05)
    frames = realsense_obj.get_frames()
    
    for serial, frame_obj in frames.items():
      color_image = frame_obj["color_image"]

      _, _, charuco_corners, charuco_corner_ids, _ = charuco_obj.getCornersAndIds(color_image)

      camera_matrix = realsense_obj.devices[serial][realsense_obj.CAMERA_MATRIX_KEY]
      distortion_coeff = realsense_obj.devices[serial][realsense_obj.DISTORTION_COEFFS_KEY]
      rvec = np.empty(1)
      tvec = np.empty(1)
      _, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
        charuco_corners, charuco_corner_ids, charuco_obj.BOARD, 
        camera_matrix, distortion_coeff, rvec, tvec
      )

      device_info = device_transforms.get(serial, {})
      device_info.setdefault("rvec_accum", []).append(rvec)
      device_info.setdefault("tvec_accum", []).append(tvec)
      device_transforms[serial] = device_info

  for serial, data in device_transforms.items():
    rvec_avg = helpers.average_rvecs(data["rvec_accum"])
    tvec_avg = np.mean(np.stack(data["tvec_accum"], axis=0), axis=0)
    device_transforms[serial] = (rvec_avg, tvec_avg)
  
  print("Transform averaging complete")
  return device_transforms


def getInstanceSegmentedPointCloud(
  realsense_obj,
  device_transforms,
  detectron2_config,
  dataset_name,
  num_views: int = 1,
  alignment_correction_transforms: dict = None,
  bilat_smoothing: bool = False,
  median_filter: bool = False
):
  # Build model ONCE outside the loop
  whole_finger_seg_model = build_model(detectron2_config)
  whole_finger_seg_model.eval()
  DetectionCheckpointer(whole_finger_seg_model).load(detectron2_config.MODEL.WEIGHTS)
  metadata = MetadataCatalog.get(dataset_name)
  class_names = metadata.thing_classes
  
  inference_transform = T.ResizeShortestEdge(
    [detectron2_config.INPUT.MIN_SIZE_TEST, detectron2_config.INPUT.MIN_SIZE_TEST],
    detectron2_config.INPUT.MAX_SIZE_TEST
  )
  
  def run_inference(image):
    height, width = image.shape[:2]
    image = inference_transform.get_transform(image).apply_image(image)
    image = image.astype("float32").transpose(2, 0, 1)
    inputs = {"image": torch.as_tensor(image).cuda(), "height": height, "width": width}
    with torch.no_grad():
      return whole_finger_seg_model([inputs])[0]

  view_count = 0
  filtered_xyzrgb = []
  
  while view_count < num_views:
    start_time = time.time()
    
    # Capture frames with retry logic
    max_capture_attempts = 5
    capture_attempt = 0
    all_devices_have_min_detections = False
    
    while not all_devices_have_min_detections and capture_attempt < max_capture_attempts:
        capture_attempt += 1
        
        # Add delay to ensure cameras/servos are ready
        time.sleep(0.1)  # Slightly longer delay
        
        # Capture fresh frames
        all_frames = realsense_obj.get_frames()
        print(f"Capture attempt {capture_attempt}: Got frames from {len(all_frames)} cameras")
        
        # Process each device sequentially
        device_masks = {}
        all_devices_ok = True
        
        for idx, serial in enumerate(realsense_obj.devices.keys()):
            print(f"  Processing camera {idx+1}/{len(realsense_obj.devices.keys())}: {serial}")
            
            color_image = all_frames[serial]["color_image"]
            depth_image = all_frames[serial]["depth_image"]
            
            # Run inference
            outputs = run_inference(color_image)
            instances = outputs["instances"].to("cpu")
            detected_classes = instances.pred_classes.numpy()
            detected_masks = instances.pred_masks.numpy() if instances.has("pred_masks") else None
            
            num_detections = len(detected_classes)
            print(f"    Detected {num_detections} instances")
            
            # Check if we have minimum required detections
            min_required = 3  # Adjust based on your needs
            if num_detections < min_required:
                print(f"    WARNING: Only {num_detections}/{min_required} detections, will retry capture")
                all_devices_ok = False
                break  # Break out of device loop to recapture
            
            # Apply filters if needed
            if bilat_smoothing:
                depth_float = depth_image.astype(np.float32)
                depth_image = cv2.bilateralFilter(depth_float, d=10, sigmaColor=10, sigmaSpace=50)
            if median_filter:
                depth_float = depth_image.astype(np.float32)
                depth_image = cv2.medianBlur(depth_float, 5)
            
            masks_data = {
                "masks": detected_masks,
                "classes": detected_classes,
                "color_image": color_image,
                "depth_image": depth_image
            }
            device_masks[serial] = masks_data
        
        # Check if all devices had sufficient detections
        all_devices_have_min_detections = all_devices_ok
        
        if not all_devices_have_min_detections:
            print(f"  Recapturing due to insufficient detections...")
    
    if not all_devices_have_min_detections:
        print(f"  WARNING: Failed to get sufficient detections after {max_capture_attempts} attempts")
        # You can either continue with what you have or raise an error
    
    end_time = time.time()
    print(f"Total seg inference (with retries): {end_time - start_time:.2f}s")

    # Process masks sequentially
    device_bitmasks = {}
    for serial, masks_obj in device_masks.items():
      color_bitmasks = defaultdict(list)
      
      # Process each mask sequentially
      for mask, class_id in zip(masks_obj["masks"], masks_obj["classes"]):
        color = class_names[class_id]
        color_bitmasks[color].append(mask)
        
        # Extract points from mask
        x, y = np.where(mask)
        coords = np.column_stack((y, x))
        depth = masks_obj["depth_image"][mask != 0]

        # Convert to world coordinates
        rvec, tvec = device_transforms[serial]
        world_coords_seg = p2w.pixel_to_world(
          coords, depth,
          realsense_obj.devices[serial][realsense_obj.CAMERA_MATRIX_KEY],
          rvec, tvec
        )

        # Apply alignment correction if available
        if alignment_correction_transforms and serial in alignment_correction_transforms:
          transform = alignment_correction_transforms[serial]
          R = transform[:3, :3]
          t = transform[:3, 3]
          world_coords_seg = world_coords_seg @ R.T + t

        # Get RGB colors
        rgb = masks_obj["color_image"][mask != 0][:, [2, 1, 0]] / 255.0
        xyzrgb = np.column_stack((world_coords_seg, rgb))
        filtered_xyzrgb.append(xyzrgb)

      # Create merged bitmasks for each class
      device_bitmasks[serial] = {
        cls: np.bitwise_or.reduce(masks, axis=0)
        for cls, masks in color_bitmasks.items()
      }

    view_count += 1
    print(f"capture {view_count}")

  # Stack and filter all points
  filtered_xyzrgb = np.vstack(filtered_xyzrgb)
  filtered_xyzrgb = helpers.FilterDistance(filtered_xyzrgb, [280, 350, 0])

  xyz_points, rgb_colors = np.split(filtered_xyzrgb, [3], axis=1)

  return xyz_points, rgb_colors, device_bitmasks


def makeCharucoGridPointCloud(charuco_obj, grid_resolution):
  grid_xyz = np.empty((0, 3), dtype=np.float32)
  grid_rgb = np.empty((0, 3), dtype=np.float32)
  x_vals = np.linspace(0, charuco_obj.SQUARES_VERTICALLY * charuco_obj.SQUARE_LENGTH, grid_resolution)
  y_vals = np.linspace(0, charuco_obj.SQUARES_HORIZONTALLY * charuco_obj.SQUARE_LENGTH, grid_resolution)
  for y in y_vals:
    for x in x_vals:
      grid_xyz = np.vstack((grid_xyz, [x, y, 0.0]))
      if x == 0 and y == 0:
        grid_rgb = np.vstack((grid_rgb, [0, 1, 0]))
      else:
        grid_rgb = np.vstack((grid_rgb, [1, 0, 0]))
  grid_pcd = o3d.geometry.PointCloud()
  grid_pcd.points = o3d.utility.Vector3dVector(grid_xyz)
  grid_pcd.colors = o3d.utility.Vector3dVector(grid_rgb)

  return grid_pcd


def getJointAxisKeypoints(cfg, frame, dataset_name, realsense_obj, cam_serial, axis_dim, device_trans):
  color_image = frame["color_image"]
  depth_image = frame["depth_image"]
  camera_matrix = realsense_obj.devices[cam_serial][realsense_obj.CAMERA_MATRIX_KEY]
  rvec, tvec = device_trans[cam_serial]

  # Build model
  model = build_model(cfg)
  model.eval()
  DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
  
  inference_transform = T.ResizeShortestEdge(
    [cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST],
    cfg.INPUT.MAX_SIZE_TEST
  )
  
  def run_inference(image):
    height, width = image.shape[:2]
    image = inference_transform.get_transform(image).apply_image(image)
    image = image.astype("float32").transpose(2, 0, 1)
    inputs = {"image": torch.as_tensor(image).cuda(), "height": height, "width": width}
    with torch.no_grad():
      return model([inputs])[0]
  
  start_time = time.time()
  outputs = run_inference(color_image)

  instances = outputs["instances"].to("cpu")
  num_instances = len(instances)
  if num_instances <= 0: 
    return [], 0
    
  pred_classes = instances.pred_classes.numpy()
  pred_keypoints = instances.pred_keypoints.numpy() if instances.has("pred_keypoints") else None

  end_time = time.time()
  duration = end_time - start_time
  print(f"run_inference execution time: {duration}")

  metadata = MetadataCatalog.get(dataset_name)
  class_names = metadata.thing_classes
  keypoint_names = metadata.keypoint_names

  parts_list = []
  for i, class_id in enumerate(pred_classes):
    class_name = class_names[class_id]
    keypoints = pred_keypoints[i]

    part_data = {}
    pixel_points = []
    obj_points = []
    realworld_keypoints = {}
    center_pixel_coord = []
    
    for j, (x, y, score) in enumerate(keypoints):
      kp_name = keypoint_names[j]

      x, y = int(x), int(y)
      pixel_points.append([x, y])
      obj_points.append(axis_dim[kp_name])

      world_coords = p2w.pixel_to_world(
        [[x, y]], [depth_image[y][x]],
        camera_matrix, rvec, tvec,
      )
      realworld_keypoints[kp_name] = world_coords
      center_pixel_coord = [x, y]
    
    # Solve PnP for rotation
    success, part_rvec, part_tvec = cv2.solvePnP(
      np.array(obj_points, dtype=np.float32),
      np.array(pixel_points, dtype=np.float32),
      camera_matrix, None,
      flags=cv2.SOLVEPNP_P3P
    )

    part_data["keypoints"] = realworld_keypoints
    part_data["center_pixel_coord"] = center_pixel_coord
    part_data["name"] = class_name
    parts_list.append(part_data)

  return parts_list, num_instances


def getDevicePointclouds(realsense_obj, device_transforms):
  device_pcds = {}
  voxel_size = 0.5
  
  frames = realsense_obj.get_frames()
  
  for serial, frame_obj in frames.items():
    color_image = frame_obj["color_image"]
    depth_image = frame_obj["depth_image"]

    h, w = depth_image.shape
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    depth = depth_image.flatten()

    # Filter out invalid depth
    valid = depth > 0
    xx = xx.flatten()[valid]
    yy = yy.flatten()[valid]
    depth = depth[valid]

    pixel_coords = np.stack([xx, yy], axis=1)
    rvec, tvec = device_transforms[serial]
    world_coords_curr = p2w.pixel_to_world(
      pixel_coords, depth,
      realsense_obj.devices[serial][realsense_obj.CAMERA_MATRIX_KEY],
      rvec, tvec,
    )
    colors_curr = color_image[yy, xx][:, [2, 1, 0]].astype(np.float32) / 255.0

    xyzrgb = np.column_stack((world_coords_curr, colors_curr))
    world_coords = helpers.FilterDistance(xyzrgb, [280, 350, 0])

    world_coords, colors = np.split(world_coords, [3], axis=1)

    curr_pcd = o3d.geometry.PointCloud()
    curr_pcd.points = o3d.utility.Vector3dVector(world_coords)
    curr_pcd.colors = o3d.utility.Vector3dVector(colors)

    pcd_down = curr_pcd.voxel_down_sample(voxel_size)

    device_pcds[serial] = pcd_down
  return device_pcds


def getDeviceAlignmentTransformation(device_pcds, with_color_icp: bool = False) -> dict:
  voxel_size = 0.01
  count = 0
  transforms = defaultdict()
  target_pcd = None
  cumulative_target = None
  cumulative_target_with_color_icp = None
  
  for serial, source_pcd in device_pcds.items():
    print(f"count: {count}")
    if count == 0:
      target_pcd = cumulative_target = cumulative_target_with_color_icp = source_pcd
      count += 1
      continue

    # Perform ICP registration
    icp_res = o3d.pipelines.registration.registration_icp(
      source_pcd, cumulative_target, 6,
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

  return transforms