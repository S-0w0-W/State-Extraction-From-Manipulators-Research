import torch, json, cv2, sys, time, copy
import numpy as np
import open3d as o3d
import networkx as nx
from dataclasses import dataclass
from typing import List

from collections import defaultdict
from skimage.morphology import medial_axis


from RealsenseCameraData import MultiRealSenseCameras
from CharucoCalibration import CharucoCalibrate
from utils import alignment, pixel_to_world, curve, icpfit

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import transforms as T

class StateExtraction():
  def __init__(
    self,
    seg_config_file_path,
    min_bounds = [-100,30,-280],
    max_bounds = [360,320,-30],
  ):
    # store paths/params only
    with open(seg_config_file_path) as f:
      self.seg_config_file = json.load(f)
      self.seg_val_config_path = self.seg_config_file["use_config"]
    self.min_bounds = min_bounds
    self.max_bounds = max_bounds

    # initialized later
    self.cameras = None
    self.charuco = None
    self.transforms = None
    self.seg_cfg = None
    self.seg_merged_name = ""
    self.seg_metadata = None
    self.seg_model = None
    self.seg_inference_transform = None
    
    self.alignment_transforms = None
    self.aligned_pcd = None
    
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
  
  def init_segmentation(self):
    dataset_names = [d["name"] for d in self.seg_config_file["datasets"]]
    seg_merged_name = "+".join(dataset_names)

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
      "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.merge_from_file(self.seg_val_config_path)

    MetadataCatalog.get(seg_merged_name).thing_classes = self.seg_config_file["class_names"]
    self.seg_cfg = cfg
    self.seg_metadata = MetadataCatalog.get(seg_merged_name)
    
    self.seg_merged_name = seg_merged_name
    
    whole_finger_seg_model = build_model(self.seg_cfg)
    whole_finger_seg_model.eval()
    DetectionCheckpointer(whole_finger_seg_model).load(self.seg_cfg.MODEL.WEIGHTS)
    self.seg_model = whole_finger_seg_model
    
    self.seg_inference_transform = T.ResizeShortestEdge(
      [self.seg_cfg.INPUT.MIN_SIZE_TEST, self.seg_cfg.INPUT.MIN_SIZE_TEST],
      self.seg_cfg.INPUT.MAX_SIZE_TEST
    )
    
  def initialise(self):
    """Initialize everything in order."""
    self.init_cameras()
    self.init_segmentation()
    
  def vis_detection(self):
    while True:
      if cv2.waitKey(1) & 0xFF == ord('q'):
        break
      
      for device in self.cameras.devices:
        color_image, depth_image, _, _ = device.getFrame()

        # image for visualisation
        vis_img = color_image.copy()

        # segmentation outputs
        seg_outputs = run_inference(color_image, self.seg_inference_transform, self.seg_model)
        seg_instances = seg_outputs["instances"].to("cpu")
        seg_boxes = seg_instances.pred_boxes.tensor.numpy()
        seg_scores = seg_instances.scores.numpy()
        seg_classes = seg_instances.pred_classes.numpy()
        seg_masks = seg_instances.pred_masks.numpy() if seg_instances.has("pred_masks") else None

        for i in range(len(seg_instances)):
          color = tuple(np.random.randint(0, 255, 3).tolist())

          # draw mask
          if seg_masks is not None:
            mask = seg_masks[i]
            vis_img[mask] = (0.6 * np.array(color) + 0.4 * vis_img[mask]).astype(np.uint8)

          # draw bbox
          x1, y1, x2, y2 = seg_boxes[i].astype(int)
          cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)

          # label with class + score
          class_names = self.seg_metadata.thing_classes
          label = f"{class_names[seg_classes[i]]}: {seg_scores[i]:.2f}"
          cv2.putText(vis_img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.imshow(f"camera {device.serial}", vis_img)
      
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
  
  def getAllDeviceSegmentXYZRGB(self, min_detected_classes_num = 1):
    filtered_xyzrgb = []
    device_masks = {}
    for device in self.cameras.devices:
      serial = device.serial
      color_image, depth_image, _, _ = device.getFrame()
      height, width, channels = color_image.shape
      
      color_bitmasks = defaultdict(list)
      masks, classes = self.getTargetMasks(color_image) or np.ones((height, width), dtype=bool)
      for mask, class_id in zip(masks, classes):
        class_names = self.seg_metadata.thing_classes
        color = class_names[class_id]
        color_bitmasks[color].append(mask)
        
        x, y = np.where(mask)
        coords = np.column_stack((y, x))
        depth = depth_image[mask != 0]

        # Convert to world coordinates
        rvec, tvec = self.transforms[serial]
        world_coords_seg = pixel_to_world.pixel_to_world(
          coords, depth,
          device.camera_matrix,
          rvec, tvec
        )

        # Apply alignment correction if available
        if self.alignment_transforms and serial in self.alignment_transforms:
          transform = self.alignment_transforms[serial]
          R = transform[:3, :3]
          t = transform[:3, 3]
          world_coords_seg = world_coords_seg @ R.T + t

        # Get RGB colors
        rgb = color_image[mask != 0][:, [2, 1, 0]] / 255.0
        xyzrgb = np.column_stack((world_coords_seg, rgb))
        filtered_xyzrgb.append(xyzrgb)
      
      # Create merged bitmasks for each class
      device_masks[serial] = {
        cls: np.bitwise_or.reduce(masks, axis=0)
        for cls, masks in color_bitmasks.items()
      }

      x, y = np.where(mask)
      coords = np.column_stack((y, x))
      depth = depth_image[mask != 0]

      # Convert to world coordinates
      rvec, tvec = self.transforms[serial]
      world_coords_seg = pixel_to_world.pixel_to_world(
        coords, depth,
        device.camera_matrix,
        rvec, tvec
      )

      # Apply alignment correction if available
      if self.alignment_transforms and serial in self.alignment_transforms:
        transform = self.alignment_transforms[serial]
        R = transform[:3, :3]
        t = transform[:3, 3]
        world_coords_seg = world_coords_seg @ R.T + t

      # Get RGB colors
      rgb = color_image[mask != 0][:, [2, 1, 0]] / 255.0
      xyzrgb = np.column_stack((world_coords_seg, rgb))
      filtered_xyzrgb.append(xyzrgb)

    # Stack and filter all points
    filtered_xyzrgb = np.vstack(filtered_xyzrgb)
    filtered_xyzrgb = alignment.FilterDistance(filtered_xyzrgb, self.max_bounds, self.min_bounds)

    xyz_points, rgb_colors = np.split(filtered_xyzrgb, [3], axis=1)

    return xyz_points, rgb_colors, device_masks
  
  def getTargetMasks(self, color_image):
    # Run inference
    outputs = run_inference(color_image, self.seg_inference_transform, self.seg_model)
    instances = outputs["instances"].to("cpu")
    detected_classes = instances.pred_classes.numpy()
    detected_masks = instances.pred_masks.numpy() if instances.has("pred_masks") else None

    # # Apply filters on depth
    # depth_float = depth_image.astype(np.float32)
    # depth_image = cv2.bilateralFilter(depth_float, d=15, sigmaColor=20, sigmaSpace=10)

    return detected_masks, detected_classes

def run_inference(image, inference_transform, model):
  height, width = image.shape[:2]
  image = inference_transform.get_transform(image).apply_image(image)
  image = image.astype("float32").transpose(2, 0, 1)
  inputs = {"image": torch.as_tensor(image).cuda(), "height": height, "width": width}
  with torch.no_grad():
    return model([inputs])[0]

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

class PolynomialCurveStateExtraction(StateExtraction):
  def __init__(
    self,
    seg_config_file_path,
    tentacle_base_width = 29.5,
    tentacle_length = 240,
  ):
    super().__init__(seg_config_file_path)
    
    # store paths/params only
    self.tentacle_base_width = tentacle_base_width
    self.tentacle_length = tentacle_length
    
  def getTentacleMedialXYZ(self, existing_frames = None, existing_masks = None, use_longest_path = False):
    combined_xyz = []
    separated_xyz = {}
    
    for device in self.cameras.devices:
      serial = device.serial
      color_image, depth_image, _, _ = device.getFrame()
      height, width, channels = color_image.shape

      # Apply filters on depth
      depth_float = depth_image.astype(np.float32)
      depth_image = cv2.bilateralFilter(depth_float, d=15, sigmaColor=100, sigmaSpace=20)
      
      mask, classes = super().getTargetMasks(color_image) or np.ones((height, width), dtype=bool)

      skeleton, distance = medial_axis(mask, return_distance=True)
      
      if use_longest_path:
        G = curve.skeleton_to_graph(skeleton)

        # 1st BFS
        nodeA = list(G.nodes)[0]
        lengths = nx.single_source_dijkstra_path_length(G, nodeA)
        nodeB = max(lengths, key=lengths.get)

        # 2nd BFS
        lengths2, paths2 = nx.single_source_dijkstra(G, nodeB)
        nodeC = max(lengths2, key=lengths2.get)
        longest_path = paths2[nodeC]     # list of (y,x) pixels
        longest_path = np.array(longest_path)

        # longest_path = filter_path(longest_path, (150, height), (0, width))
        skeleton = np.zeros((height, width))
        skeleton[longest_path[:, 0], longest_path[:, 1]] = 1
        skeleton = skeleton > 0
        
      # Extract points from mask
      x, y = np.where(skeleton)
      coords = np.column_stack((y, x))
      depth = depth_image[skeleton]

      # Convert to world coordinates
      rvec, tvec = self.transforms[serial]
      world_coords_seg = pixel_to_world.pixel_to_world(
        coords, depth,
        device.camera_matrix,
        rvec, tvec
      )

      # Apply alignment correction if available
      if self.alignment_transforms and serial in self.alignment_transforms:
        transform = self.alignment_transforms[serial]
        R = transform[:3, :3]
        t = transform[:3, 3]
        world_coords_seg = world_coords_seg @ R.T + t

      world_coords_seg_copy = copy.deepcopy(world_coords_seg)
      world_coords_seg_copy = alignment.FilterDistance(world_coords_seg_copy, self.max_bounds, self.min_bounds)
      
      combined_xyz.append(world_coords_seg_copy)
      separated_xyz[serial] = world_coords_seg_copy

    combined_xyz = np.vstack(combined_xyz)
    return combined_xyz, separated_xyz
  
  def fitMedialAxisToCurve(self, existing_axis_points):
    medial_axis_curves = {}
    for serial, medial_axis_xyz in existing_axis_points.items():
      medial_axis_curves[serial] = self.fitPointsToCurve(medial_axis_xyz, num_samples=200)
    
    return medial_axis_curves
  
  def fitPointsToCurve(
    self,
    xyz,
    fit_type = 'polynomial',
    num_coeffs = 8,
    num_samples = 100,
  ):
    match fit_type:
      case 'b_spline':
        fit_func = curve.fitBSplineCurve
      case _:
        fit_func = curve.fitPolynomialCurve
        
    ordered_xyz = curve.orderPointsByDistance(xyz, start_at_highest = True)
    
    coeffs_x, coeffs_y, coeffs_z = fit_func(ordered_xyz, num_coeffs)
    curve_points = curve.eval_curve(coeffs_x, coeffs_y, coeffs_z, num_samples)
    
    return curve_points, (coeffs_x, coeffs_y, coeffs_z)

@dataclass
class KeypointObj:
  class_name: str
  center_point: List[int]
  in_point: List[int]
  out_point: List[int]
  upcenter_point: List[int]

class ICPTransformStateExtraction(StateExtraction):
  def __init__(
    self,
    seg_config_file_path,
    keypoint_config_file_path,
    models_dir,
    tentacle_base_width = 29.5,
    tentacle_length = 240,
  ):
    super().__init__(seg_config_file_path)
    
    # store paths/params only
    with open(keypoint_config_file_path) as f:
      self.keypoint_config_file = json.load(f)
      self.keypoint_val_config_path = self.keypoint_config_file["use_config"]
    self.models_dir = models_dir
    self.tentacle_base_width = tentacle_base_width
    self.tentacle_length = tentacle_length
    
    # initialized later
    self.keypoints_cfg = None
    self.keypoint_merged_name = ""
    self.keypoints_metadata = None
    self.keypoint_model = None
    self.keypoint_inference_transform = None
    self.models = None
    
  def initialise(self):
    super().initialise()
    self.init_keypoints()
    self.init_models()
  
  def init_keypoints(self):
    dataset_names = [d["name"] for d in self.keypoint_config_file["datasets"]]
    keypoint_merged_name = "+".join(dataset_names)

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
      "COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
    print("keypoint init:", self.keypoint_val_config_path)
    cfg.merge_from_file(self.keypoint_val_config_path)
    
    MetadataCatalog.get(keypoint_merged_name).keypoint_names = self.keypoint_config_file["keypoint_names"]
    MetadataCatalog.get(keypoint_merged_name).keypoint_flip_map = [tuple(self.keypoint_config_file["keypoint_flip_map"])]
    MetadataCatalog.get(keypoint_merged_name).thing_classes = self.keypoint_config_file["class_names"]

    self.keypoints_cfg = cfg
    self.keypoints_metadata = MetadataCatalog.get(keypoint_merged_name)
    self.keypoint_merged_name = keypoint_merged_name
    
    multi_finger_keypoint_model = build_model(self.keypoints_cfg)
    multi_finger_keypoint_model.eval()
    DetectionCheckpointer(multi_finger_keypoint_model).load(self.keypoints_cfg.MODEL.WEIGHTS)
    metadata = MetadataCatalog.get(self.keypoint_merged_name)
    class_names = metadata.thing_classes
    self.keypoint_model = multi_finger_keypoint_model
    
    self.keypoint_inference_transform = T.ResizeShortestEdge(
      [self.keypoints_cfg.INPUT.MIN_SIZE_TEST, self.keypoints_cfg.INPUT.MIN_SIZE_TEST],
      self.keypoints_cfg.INPUT.MAX_SIZE_TEST
    )
    
  def init_models(self):
    models = icpfit.getModelsFromDir(self.models_dir, 10, True, True)
    origin = [0, 0, 0]
    for model_obj in models:
      model = model_obj['model']
      color, part = model_obj['path']
      if color in ['blue', 'yellow']:
        R = model.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
        model.rotate(R, center=origin)
    self.models = models
    
  def getAllDeviceMultifingerKeypoints(self):
    # Get finger segment keypoints
    sorted_finger_keypoints = defaultdict(lambda: defaultdict(list))

    # Get all 6 expected segments with timeout protection
    max_attempts = 10  # Prevent infinite loop
    attempt = 0
    
    found_count = 0
    while found_count < 6 and attempt < max_attempts:
      attempt += 1

      found_count = 0
      device_masks = {}
      for device in self.cameras.devices:
        serial = device.serial
        color_image, depth_image, _, _ = device.getFrame()
        height, width, channels = color_image.shape
        valid_mask_colors = []
        
        mask, classes = super().getTargetMasks(color_image)

        # Only 2 cameras will be used for keypoints
        if serial == '211422061480':
          valid_mask_colors = ['blue', 'gray']
        elif serial == '211422062075':
          valid_mask_colors = ['yellow', 'red']
        else:
          continue
          
        detected_keypoints = self.getJointAxisKeypoints(color_image)
        
        # Filter keypoints into their respective colors/segmentation classes
        for part_name, keypoints in detected_keypoints.items():
          for color, mask in device_masks[serial].items():
            keypoint_x, keypoint_y = keypoints['center'][0], keypoints['center'][1]
            if icpfit.has_overlap(mask, int(keypoint_x), int(keypoint_y), 5) and (color.lower() in valid_mask_colors):
              sorted_finger_keypoints[color.lower()][part_name].append(keypoints)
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
      if not (sorted_finger_keypoints[color] and sorted_finger_keypoints[color][part]): 
        print(f"Skipping {color}/{part} - not detected in keypoints")
        continue
      center_point = sorted_finger_keypoints[color][part][0]['keypoints']['center'][0]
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
    
    return sorted_finger_keypoints

  def getJointAxisKeypoints(self, color_image):
    outputs = run_inference(color_image, self.keypoint_inference_transform, self.keypoint_model)
    instances = outputs["instances"].to("cpu")
    pred_classes = instances.pred_classes.numpy()
    pred_keypoints = instances.pred_keypoints.numpy() if instances.has("pred_keypoints") else None

    metadata = MetadataCatalog.get(self.keypoint_merged_name)
    class_names = metadata.thing_classes
    keypoint_names = metadata.keypoint_names

    detected_keypoints = defaultdict(lambda:defaultdict(List))
    for i, class_id in enumerate(pred_classes):
      class_name = class_names[class_id]
      keypoints = pred_keypoints[i]
      for j, (x, y, score) in enumerate(keypoints):
        kp_name = keypoint_names[j]
        detected_keypoints[class_name][kp_name] = [x, y]

    return detected_keypoints
  
  def vis_detection(self):
    while True:
      if cv2.waitKey(1) & 0xFF == ord('q'):
        break
      
      for device in self.cameras.devices:
        color_image, depth_image, _, _ = device.getFrame()

        # image for visualisation
        vis_img = color_image.copy()

        # segmentation outputs
        seg_outputs = run_inference(color_image, self.seg_inference_transform, self.seg_model)
        seg_instances = seg_outputs["instances"].to("cpu")
        seg_boxes = seg_instances.pred_boxes.tensor.numpy()
        seg_scores = seg_instances.scores.numpy()
        seg_classes = seg_instances.pred_classes.numpy()
        seg_masks = seg_instances.pred_masks.numpy() if seg_instances.has("pred_masks") else None

        for i in range(len(seg_instances)):
          color = tuple(np.random.randint(0, 255, 3).tolist())

          # draw mask
          if seg_masks is not None:
            mask = seg_masks[i]
            vis_img[mask] = (0.6 * np.array(color) + 0.4 * vis_img[mask]).astype(np.uint8)

          # draw bbox
          x1, y1, x2, y2 = seg_boxes[i].astype(int)
          cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)

          # label with class + score
          class_names = self.seg_metadata.thing_classes
          label = f"{class_names[seg_classes[i]]}: {seg_scores[i]:.2f}"
          cv2.putText(vis_img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        if device.serial in ["211422061480", "211422062075"]:
          keypoint_outputs = run_inference(color_image, self.keypoint_inference_transform, self.keypoint_model)
          keypoint_instances = keypoint_outputs["instances"].to("cpu")
          keypoint_classes = keypoint_instances.pred_classes.numpy()
          keypoint_points = keypoint_instances.pred_keypoints.numpy() if keypoint_instances.has("pred_keypoints") else None

          for person_kpts in keypoint_points:     # loop over each detected person
            for x, y, prob in person_kpts:
              cv2.circle(vis_img, (int(x), int(y)), 3, (0, 255, 0), -1)

        # show visualised image
        cv2.imshow(f"camera {device.serial}", vis_img)