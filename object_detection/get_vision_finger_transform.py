import torch, detectron2, numpy as np, os, json, cv2, random, sys, time
import open3d as o3d
from cares_lib.vision.STagDetector import STagDetector
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import utils.pixel_to_world as p2w
import utils.helper as helpers
import utils.alignment as alignment
import copy

from detectron2 import model_zoo
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.engine import DefaultPredictor, DefaultTrainer, DefaultTrainer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, DatasetCatalog, detection_utils, build_detection_train_loader
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import transforms as T

sys.path.insert(0, '/home/anyone/Documents/masters')
from cares_lib.vision.STagDetector import STagDetector
from realsense_camera_d400s.charuco_calibration import CharucoCalibrate as cc
from realsense_camera_d400s.camera_data import RealSenseCameraData as RS

FINGER_WHOLE_CONFIG_FILE = "/home/anyone/Documents/masters/object_detection/configs/fingers_whole/finger_whole_training_setup.json"
RBG_VAL_CONFIG_PATH = "/home/anyone/Documents/masters/object_detection/configs/fingers_whole/rgb_val.yaml"
FINGER_KEYPOINT_AXIS_VAL_CONFIG_PATH = "/home/anyone/Documents/masters/object_detection/configs/fingers_axis/rgb_val.yaml"
FINGER_KEYPOINT_CONFIG_FILE = "/home/anyone/Documents/masters/object_detection/configs/fingers_axis/finger_keypoint_axis_training_setup.json"

def GetAvgDeviceRvecTvecs(realsense_obj, charuco_obj, num_avg: int = 10):
  device_transforms = {}
  for _ in range(num_avg):
    frames = realsense_obj.get_frames()
    for serial, frame_obj in frames.items():
      color_image = frame_obj["color_image"]

      _, _, charuco_corners, charuco_corner_ids,  _ = charuco_obj.getCornersAndIds(color_image)

      camera_matrix = realsense_obj.devices[serial][realsense_obj.CAMERA_MATRIX_KEY]
      distortion_coeff = realsense_obj.devices[serial][realsense_obj.DISTORTION_COEFFS_KEY]
      rvec = np.empty(1)
      tvec = np.empty(1)
      _, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(charuco_corners, charuco_corner_ids, charuco_obj.BOARD, camera_matrix, distortion_coeff, rvec, tvec)

      device_info = {}
      if serial in device_transforms.keys():
        device_info = device_transforms[serial]
      device_info.setdefault("rvec_accum", []).append(rvec)
      device_info.setdefault("tvec_accum", []).append(tvec)
      device_transforms.setdefault(serial, device_info)

  for serial, data in device_transforms.items():
    rvec_avg = helpers.average_rvecs(data["rvec_accum"])
    tvec_avg = np.mean(np.stack(data["tvec_accum"], axis=0), axis=0)
    device_transforms[serial] = (rvec_avg, tvec_avg)

  return device_transforms

def getInstanceSegmentedPointCloud(
  realsense_obj,
  device_transforms,
  detectron2_config,
  dataset_name,
  num_views:int = 1,
  alignment_correction_transforms:dict = None,
  bilat_smoothing: bool = False,
  median_filter: bool = False
):
  whole_finger_seg_model = build_model(detectron2_config)
  whole_finger_seg_model.eval()
  DetectionCheckpointer(whole_finger_seg_model).load(detectron2_config.MODEL.WEIGHTS)
  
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

  metadata = MetadataCatalog.get(dataset_name)
  class_names = metadata.thing_classes

  view_count = 0
  filtered_xyzrgb = []
  while view_count < num_views:
    device_masks = {}
    for serial, device in realsense_obj.devices.items():
      masks_data = {}
      detected_masks = []
      detected_classes = []
      depth_image = np.empty(1)
      outputs = None

      print(len(detected_masks))
      while (len(detected_masks) < 3):
        all_frames = realsense_obj.get_frames()
        color_image = all_frames[serial]["color_image"]
        depth_image = all_frames[serial]["depth_image"]

        outputs = run_inference(color_image)
        instances = outputs["instances"].to("cpu")
        boxes = instances.pred_boxes.tensor.numpy()
        scores = instances.scores.numpy()
        detected_classes = instances.pred_classes.numpy()
        detected_masks = instances.pred_masks.numpy() if instances.has("pred_masks") else None

      if bilat_smoothing:
        depth_float_bilat_smoothing = depth_image.astype(np.float32)
        depth_image = cv2.bilateralFilter(depth_float_bilat_smoothing, d=15, sigmaColor=5, sigmaSpace=80)
      if median_filter:
        depth_float_median_filter = depth_image.astype(np.float32)
        depth_image = cv2.medianBlur(depth_float_median_filter, 5)

      masks_data["masks"] = detected_masks
      masks_data["classes"] = detected_classes
      masks_data["color_image"] = color_image
      masks_data["depth_image"] = depth_image
      device_masks[serial] = masks_data

    device_bitmasks = {}
    for serial, masks_obj in device_masks.items():
      color_bitmasks = defaultdict(list)
      for mask, class_id in zip(masks_obj["masks"], masks_obj["classes"]):
        color = class_names[class_id]
        color_bitmasks[color].append(mask)

        x, y = np.where(mask)
        coords = np.column_stack((y, x))

        depth = masks_obj["depth_image"][mask != 0]

        rvec, tvec = device_transforms[serial]
        world_coords_seg = p2w.pixel_to_world(
          coords, depth,
          realsense_obj.devices[serial][realsense_obj.CAMERA_MATRIX_KEY],
          rvec, tvec
        )

        if alignment_correction_transforms and serial in alignment_correction_transforms.keys():
          transform = alignment_correction_transforms[serial]
          R = transform[:3, :3]  # 3x3 rotation
          t = transform[:3, 3]   # translation vector
          world_coords_seg = world_coords_seg @ R.T + t

        rgb = masks_obj["color_image"][mask != 0][:, [2, 1, 0]] / 255.0
        xyzrgb = np.column_stack((world_coords_seg, rgb))
        filtered_xyzrgb.append(xyzrgb)
      device_bitmasks[serial] = {
        cls: np.bitwise_or.reduce(masks, axis=0)
        for cls, masks in color_bitmasks.items()
      }
    view_count += 1
    print(f"capture {view_count}")
  filtered_xyzrgb = np.vstack(filtered_xyzrgb)
  filtered_xyzrgb = helpers.FilterDistance(filtered_xyzrgb, [280, 350, 0])

  xyz_points, rgb_colors = np.split(filtered_xyzrgb, [3], axis=1)

  return xyz_points, rgb_colors, device_bitmasks

def getInstanceSegmentedPointCloud2(
  realsense_obj,
  device_transforms,
  detectron2_config,
  dataset_name,
  num_views:int = 1,
  alignment_correction_transforms:dict = None,
  bilat_smoothing: bool = False,
  median_filter: bool = False
):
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

  def process_device(serial):
    masks_data = {}
    detected_masks = []
    detected_classes = []
    depth_image = np.empty(1)
    outputs = None

    # print(f"cam {serial}")
    # while len(detected_masks) < 3:
    all_frames = realsense_obj.get_frames()
    color_image = all_frames[serial]["color_image"]
    depth_image = all_frames[serial]["depth_image"]

    outputs = run_inference(color_image)
    instances = outputs["instances"].to("cpu")
    boxes = instances.pred_boxes.tensor.numpy()
    scores = instances.scores.numpy()
    detected_classes = instances.pred_classes.numpy()
    detected_masks = (
      instances.pred_masks.numpy() if instances.has("pred_masks") else None
    )

    if bilat_smoothing:
      depth_float = depth_image.astype(np.float32)
      depth_image = cv2.bilateralFilter(depth_float, d=15, sigmaColor=5, sigmaSpace=80)
    if median_filter:
      depth_float = depth_image.astype(np.float32)
      depth_image = cv2.medianBlur(depth_float, 5)

    masks_data["masks"] = detected_masks
    masks_data["classes"] = detected_classes
    masks_data["color_image"] = color_image
    masks_data["depth_image"] = depth_image
    return serial, masks_data
  
  def process_mask(serial, masks_obj, mask, class_id):
    color = class_names[class_id]
    x, y = np.where(mask)
    coords = np.column_stack((y, x))

    depth = masks_obj["depth_image"][mask != 0]

    rvec, tvec = device_transforms[serial]
    world_coords_seg = p2w.pixel_to_world(
      coords, depth,
      realsense_obj.devices[serial][realsense_obj.CAMERA_MATRIX_KEY],
      rvec, tvec
    )

    if alignment_correction_transforms and serial in alignment_correction_transforms:
      transform = alignment_correction_transforms[serial]
      R = transform[:3, :3]  # rotation
      t = transform[:3, 3]   # translation
      world_coords_seg = world_coords_seg @ R.T + t

    rgb = masks_obj["color_image"][mask != 0][:, [2, 1, 0]] / 255.0
    xyzrgb = np.column_stack((world_coords_seg, rgb))

    return color, mask, xyzrgb

  view_count = 0
  filtered_xyzrgb = []
  while view_count < num_views:
    start_time = time.time() 
    device_masks = {}
    with ThreadPoolExecutor() as executor:
      futures = [executor.submit(process_device, serial) for serial in realsense_obj.devices.keys()]
      for future in as_completed(futures):
        serial, masks_data = future.result()
        device_masks[serial] = masks_data
    end_time = time.time()
    print(f"total threaded seg inference: {end_time - start_time}")

    device_bitmasks = {}
    # total_mask_start_time = time.time() 
    for serial, masks_obj in device_masks.items():
      color_bitmasks = defaultdict(list)
      futures = []
      # start_time = time.time() 
      with ThreadPoolExecutor() as executor:
        for mask, class_id in zip(masks_obj["masks"], masks_obj["classes"]):
          futures.append(executor.submit(process_mask, serial, masks_obj, mask, class_id))

        for future in futures:
          color, mask, xyzrgb = future.result()
          color_bitmasks[color].append(mask)
          filtered_xyzrgb.append(xyzrgb)
      # end_time = time.time()
      # print(f"{serial} mask process duration: {end_time - start_time}")

      device_bitmasks[serial] = {
        cls: np.bitwise_or.reduce(masks, axis=0)
        for cls, masks in color_bitmasks.items()
      }
    # end_time = time.time()
    # print(f"total mask process duration: {end_time - total_mask_start_time}")

    view_count += 1
    print(f"capture {view_count}")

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

  # Instances object
  instances = outputs["instances"].to("cpu")
  num_instances = len(instances)
  if num_instances <= 0: return 0
  pred_classes = instances.pred_classes.numpy()
  pred_keypoints = instances.pred_keypoints.numpy() if instances.has("pred_keypoints") else None

  end_time = time.time()
  duration = end_time - start_time
  print(f"run_inference execution time: {duration}")

  # Metadata
  metadata = MetadataCatalog.get(dataset_name)
  class_names = metadata.thing_classes
  keypoint_names = metadata.keypoint_names

  parts_list = []
  # Loop through detections
  for i, class_id in enumerate(pred_classes):
    class_name = class_names[class_id]
    keypoints = pred_keypoints[i]  # shape (K, 3)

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
        camera_matrix,
        rvec,
        tvec,
      )
      realworld_keypoints[kp_name] = world_coords
      center_pixel_coord = [x, y]
    # calc rotation:
    success, part_rvec, part_tvec = cv2.solvePnP(
      np.array(obj_points, dtype=np.float32),
      np.array(pixel_points, dtype=np.float32),
      camera_matrix,
      None,
      flags=cv2.SOLVEPNP_P3P
    )

    # projected_points, _ = cv2.projectPoints(
    #   np.array(obj_points, dtype=np.float32), part_rvec, part_tvec, camera_matrix, None
    # )

    # # Compute reprojection error
    # error = np.mean(np.linalg.norm(pixel_points - projected_points.squeeze(), axis=1))
    # # print(f"{class_name} Reprojection error:", error)

    # rotation_matrix, _ = cv2.Rodrigues(part_rvec)

    part_data["keypoints"] = realworld_keypoints
    part_data["center_pixel_coord"] = center_pixel_coord
    # part_data["rotation"] = rotation_matrix
    # part_data["pnp_reprojection_err"] = error
    part_data["name"] =  class_name
    parts_list.append(part_data)

  return parts_list, num_instances

def getDevicePointclouds(realsense_obj, device_transforms):
  device_pcds = {}
  voxel_size=0.5
  frames = realsense_obj.get_frames()
  for serial, frame_obj in frames.items():
    color_image = frame_obj["color_image"]
    depth_image = frame_obj["depth_image"]

    h, w = depth_image.shape
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    depth = depth_image.flatten()

    # Filter out invalid depth (e.g., 0)
    valid = depth > 0
    xx = xx.flatten()[valid]
    yy = yy.flatten()[valid]
    depth = depth[valid]

    pixel_coords = np.stack([xx, yy], axis=1)
    rvec, tvec = device_transforms[serial]
    world_coords_curr = p2w.pixel_to_world(
      pixel_coords, depth,
      realsense_obj.devices[serial][realsense_obj.CAMERA_MATRIX_KEY],
      rvec,
      tvec,
    )
    colors_curr = color_image[yy, xx][:, [2, 1, 0]].astype(np.float32) / 255.0

    xyzrgb = np.column_stack((world_coords_curr, colors_curr))
    world_coords = helpers.FilterDistance(xyzrgb, [280, 350, 0])

    world_coords, colors = np.split(world_coords, [3], axis=1)
    world_coords = np.vstack(world_coords)
    colors = np.vstack(colors)

    curr_pcd = o3d.geometry.PointCloud()
    curr_pcd.points = o3d.utility.Vector3dVector(world_coords)
    curr_pcd.colors = o3d.utility.Vector3dVector(colors)

    pcd_down = curr_pcd.voxel_down_sample(voxel_size)

    device_pcds[serial]= pcd_down
  return device_pcds

def getDeviceAlignmentTransformation(device_pcds, with_color_icp:bool = False) -> dict:
  voxel_size=0.01
  count = 0
  transforms = defaultdict()
  target_pcd = None
  cumulative_target = copy.deepcopy(target_pcd)
  cumulative_target_with_color_icp = copy.deepcopy(target_pcd)
  for serial, source_pcd in device_pcds.items():
    print(f"count: {count}")
    if count == 0:
      target_pcd = cumulative_target = cumulative_target_with_color_icp = source_pcd
      count += 1
      continue

    icp_res = o3d.pipelines.registration.registration_icp(
      source_pcd, cumulative_target, 7,
      estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
      criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80)
    )
    transformed_source_pcd = copy.deepcopy(source_pcd)
    transformed_source_pcd.transform(icp_res.transformation)
    cumulative_target += transformed_source_pcd
    cumulative_target = cumulative_target.voxel_down_sample(voxel_size)

    cumulative_target_with_normals = copy.deepcopy(cumulative_target_with_color_icp)
    cumulative_target_with_normals.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    transformed_source_pcd_with_normals = copy.deepcopy(transformed_source_pcd)
    transformed_source_pcd_with_normals.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))

    transforms[serial] = icp_res.transformation

    if with_color_icp:
      # Colored ICP is better if you have RGB
      color_icp_res = o3d.pipelines.registration.registration_colored_icp(
        transformed_source_pcd_with_normals, cumulative_target_with_normals,
        max_correspondence_distance=voxel_size,   # use voxel_size here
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

def main():
  # init realsense camera and charuco board obj
  realsense_obj = RS()
  realsense_obj.start_all_pipelines()
  charuco_obj = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)

  # get Rvec and Tvec for all devices
  device_transforms = GetAvgDeviceRvecTvecs(realsense_obj, charuco_obj)

  # setup config for segmentation detection
  whole_finger_training_config = {}
  with open(FINGER_WHOLE_CONFIG_FILE) as json_file:
    whole_finger_training_config = json.load(json_file)

  dataset_names = []
  seg_merged_name = ""
  for dataset in whole_finger_training_config["datasets"]:
    dataset_names.append(dataset["name"])
  seg_merged_name = "+".join(dataset_names)

  whole_finger_seg_cfg = get_cfg()
  whole_finger_seg_cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
  whole_finger_seg_cfg.merge_from_file(RBG_VAL_CONFIG_PATH)
  whole_finger_seg_custom_metadata = MetadataCatalog.get(seg_merged_name)
  MetadataCatalog.get(seg_merged_name).thing_classes = ["Blue", "Gray", "Red", "Yellow"]
  metadata = MetadataCatalog.get(seg_merged_name)
  class_names = metadata.thing_classes

  # setup config for keypoint detection
  training_config = {}
  with open(FINGER_KEYPOINT_CONFIG_FILE) as json_file:
    training_config = json.load(json_file)

  dataset_names = []
  keypoint_merged_name = ""
  for dataset in training_config["datasets"]:
    dataset_names.append(dataset["name"])
  keypoint_merged_name = "+".join(dataset_names)

  keypoints_cfg = get_cfg()
  keypoints_cfg.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
  keypoints_cfg.merge_from_file(FINGER_KEYPOINT_AXIS_VAL_CONFIG_PATH)

  MetadataCatalog.get(keypoint_merged_name).keypoint_names = training_config["keypoint_names"]
  MetadataCatalog.get(keypoint_merged_name).keypoint_flip_map = [tuple(training_config["keypoint_flip_map"])]
  MetadataCatalog.get(keypoint_merged_name).thing_classes = training_config["thing_classes"]

  # get point cloud for each device
  device_pcds = getDevicePointclouds(realsense_obj, device_transforms)
  # get alignment correction transform for the specific devices
  device_alignment_transforms = getDeviceAlignmentTransformation(device_pcds)

  # pre rotate certain fingers
  models = alignment.GetFingerModelsFromDir("/home/anyone/Documents/masters/object_detection/3d_models/finger/fingers_ply", 10, True, True)
  origin = [0, 0, 0]
  for model_obj in models:
    model = model_obj['model']
    color, part = model_obj['path']
    if color in ['blue', 'yellow']:
      R = model.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
      model.rotate(R, center=origin)
  
  print(models)
  print("start")

  # get accumulated pointcloud from all devices
  # get segmentation detected masks for each device
  total_start_time = time.time()
  start_time = time.time()
  xyz, rgb, device_masks = getInstanceSegmentedPointCloud2(
    realsense_obj,
    device_transforms,
    whole_finger_seg_cfg,
    seg_merged_name,
    2,
    device_alignment_transforms,
    True,
  )
  end_time = time.time()
  execution_time = end_time - start_time
  print(f"getInstanceSegmentedPointCloud execution time: {execution_time}")

  # create pointcloud obj for visualising with open3d 
  xyz = np.vstack(xyz)
  rgb = np.vstack(rgb)
  pcd = o3d.geometry.PointCloud()
  pcd.points = o3d.utility.Vector3dVector(xyz)
  pcd.colors = o3d.utility.Vector3dVector(rgb)
  voxel_size = 0.5
  pcd = pcd.voxel_down_sample(voxel_size)
  pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

  if len(training_config.keys()) > 0:
    finger_axis = defaultdict(
      lambda: defaultdict(list)
    )

    start_time = time.time()
    num_detected = 0
    while(num_detected < 6):
      all_frames = realsense_obj.get_frames()

      num_detected = 0
      for serial, frame in all_frames.items():
        valid_mask_colors = []
        match serial:
          case '211422061480':
            valid_mask_colors = ['blue', 'gray']
          case '211422062075':
            valid_mask_colors = ['yellow', 'red']
          case _:
            continue
        part_list, num_detected = getJointAxisKeypoints(keypoints_cfg, frame, keypoint_merged_name, realsense_obj, serial, training_config["axis_dimensions"], device_transforms)
        # filter parts into their respective colors/segmentation classes
        for part in part_list:
          for color, mask in device_masks[serial].items():
            keypoint_x, keypoint_y = part['center_pixel_coord'][0], part['center_pixel_coord'][1]
            if helpers.has_overlap(mask, keypoint_x, keypoint_y, 10) and (color.lower() in valid_mask_colors):
              finger_axis[color.lower()][part["name"]].append(part)
    end_time = time.time()
    execution_time = end_time - start_time
    print(f"getJointAxisKeypoints loop execution time: {execution_time}")

    # for color_name, color_parts in finger_axis.items():
    #   print(f"{color_name}")
    #   for part_name, part in color_parts.items():
    #     print(f"  {part_name}")

    aligned_models = []
    start_time = time.time()

    pairs = []
    for model_obj in models:
      color, part = model_obj['path']
      if not (finger_axis[color] and finger_axis[color][part]): continue
      center_point = finger_axis[color][part][0]['keypoints']['center'][0]
      if color in ["blue", "gray"]:
        center_point = tuple(p + t for p, t in zip(center_point, (15, 15, 0)))
      else:
        center_point = tuple(p + t for p, t in zip(center_point, (-15, -15, 0)))
      icp_pair = (model_obj['model'], pcd, model_obj['path'], center_point)
      pairs.append(icp_pair)

    start_time = time.time()
    with ThreadPoolExecutor() as executor:
      threaded_icp_res = list(executor.map(lambda args: alignment.joint_icp_alignment(*args), pairs))
    end_time = time.time()
    duration = end_time - start_time
    print(f"threaded icp duration: {duration}")
    
    end_time = time.time()
    
    execution_time = end_time - total_start_time
    print(f"total transform finding time: {execution_time}")

    transforms, aligned_models, joint_path = zip(*threaded_icp_res)
    print(len(aligned_models))

    # re-organise transforms into color groups
    grouped_transforms = defaultdict(list)
    base_part_name = 'top'
    for icp_res in threaded_icp_res:
      transform, aligned_model, joint_path = icp_res
      color, part = joint_path
      grouped_transforms[color].append({
        "part_name": part,
        "trans": transform,
        "model": aligned_model
      })

    points_data = []
    lines_data = []
    curr_base = 0
    for color, parts_arr in grouped_transforms.items():
      if len(parts_arr) == 0: continue
      print(color)

      for part in parts_arr:
        part["trans"] = helpers.offset_transform_along_axis(
          part["trans"],
          'z',
          alignment.getPartOffsetTranslation(part['part_name'], True)
        )
      base_index = [i for i, part in enumerate(parts_arr) if part["part_name"] == base_part_name]
      if len(base_index) == 0: continue
      
      base_data = parts_arr.pop(base_index[0])
      other_data_array = parts_arr

      base_pos = helpers.offset_point_from_transform(base_data['trans'], 'z', alignment.getPartOffsetTranslation(base_data['part_name'], True))
      other_poses = [helpers.offset_point_from_transform(data['trans'], 'z', alignment.getPartOffsetTranslation(data['part_name'], True)) for data in other_data_array]

      points_data += [base_pos] + other_poses
      lines_data += [[curr_base, i+curr_base+1] for i in range(len(other_poses))]

      # dists = helpers.euclidean_distance_between_objects(base_data, other_data_array)
      dists = helpers.euclidean_distance_between_3d_points(base_pos, other_poses)
      print(dists)
      curr_base = len(points_data)

    points_data = np.array(points_data)
    lines_data = np.array(lines_data)

    test_point_cloud = o3d.geometry.PointCloud()
    test_point_cloud.points = o3d.utility.Vector3dVector(points_data)
    test_point_cloud.colors = o3d.utility.Vector3dVector([[0, 0, 1] for _ in range(len(points_data))]) # Blue points

    # 2. Plotting Lines
    line_colors = [[1, 0, 0] for _ in range(len(lines_data))] # Red lines

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points_data)
    line_set.lines = o3d.utility.Vector2iVector(lines_data)
    line_set.colors = o3d.utility.Vector3dVector(line_colors)

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
    # all_items = list(aligned_models) + [pcd, axis] + [test_point_cloud, line_set]
    all_items = list(aligned_models) + [pcd, axis] + [test_point_cloud, line_set]
    o3d.visualization.draw_geometries(all_items)

  realsense_obj.stop_all_pipelines()

if __name__ == '__main__':
  main()