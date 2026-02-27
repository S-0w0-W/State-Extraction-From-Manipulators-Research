import torch, numpy as np, json, cv2, sys, time
import open3d as o3d
from collections import defaultdict
import copy
from scipy.optimize import curve_fit
import networkx as nx
from itertools import combinations

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import transforms as T

from skimage.morphology import medial_axis
from scipy.interpolate import splprep, splev, make_lsq_spline, BSpline

sys.path.insert(0, '/home/anyone/Documents/masters')
from realsense_camera_d400s.charuco_calibration import CharucoCalibrate as cc
from realsense_camera_d400s.camera_data import RealSenseCameraData as RS
from object_detection.utils import pixel_to_world as p2w
from object_detection.utils import helper as helpers
from object_detection.utils import alignment as alignment

class TentacleFitting():
  def __init__(
    self,
    seg_config_file_path,
    tentacle_base_width = 29.5,
    tentacle_length = 240,
    min_bounds = [-100,30,-280],
    max_bounds = [360,320,-30],
  ):
    # store paths/params only
    with open(seg_config_file_path) as f:
      self.seg_config_file = json.load(f)
      self.seg_val_config_path = self.seg_config_file["use_config"]
    self.tentacle_base_width = tentacle_base_width
    self.tentacle_length = tentacle_length
    self.min_bounds = min_bounds
    self.max_bounds = max_bounds

    # initialized later
    self.realsense = None
    self.charuco = None
    self.transforms = None
    self.device_pcds = None
    self.alignment_transforms = None
    self.aligned_pcd = None
    self.seg_cfg = None
    self.seg_metadata = None
    self.seg_merged_name = ""
    
    self.all_frames = None
    self.seg_masks = None
    self.all_medial_axis = None
    self.all_medial_axis_curves = None

  def init_cameras(self):
    print("Initializing cameras...")
    self.realsense = RS()
    self.realsense.start_all_pipelines()
    print(f"Started {len(self.realsense.devices)} camera pipelines")
    self.charuco = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)
    print("Calculating camera transforms...")
    self.transforms = GetAvgDeviceRvecTvecs(self.realsense, self.charuco)
    print("Camera initialization complete")
  
  def init_pointclouds(self):
    self.device_pcds = getDevicePointclouds(self.realsense, self.transforms)
    self.alignment_transforms, self.aligned_pcd = getDeviceAlignmentTransformation(self.device_pcds)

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
  
  def initialize(self):
    """Initialize everything in order."""
    self.init_cameras()
    self.init_pointclouds()
    self.init_segmentation()

  def track_color(self):
    frames = self.realsense.get_frames()
    masked_images = defaultdict()
    for serial, frame_obj in frames.items():
      color_image = frame_obj["color_image"]

      # Convert BGR to HSV colorspace
      hsvFrame = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
      
      # Set range for red color 
      red_lower = np.array([136, 87, 111], np.uint8)
      red_upper = np.array([180, 255, 255], np.uint8)
      # define mask
      red_mask = cv2.inRange(hsvFrame, red_lower, red_upper)
      contours, hierarchy = cv2.findContours(red_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

      draw_img = color_image.copy()

      if contours:
        # largest contour by area
        c = max(contours, key=cv2.contourArea)
        cv2.drawContours(draw_img, [c], -1, (0, 255, 0), 2)
      else:
        # optional: draw text if nothing found
        cv2.putText(draw_img, "No red object", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

      masked_images[serial] = draw_img
    
    return masked_images

  def get_frames(self):
    self.all_frames = self.realsense.get_frames()
    all_frames_copy = copy.deepcopy(self.all_frames)

    return all_frames_copy

  def get_segment_xyzrgb(self, existing_frames = None, existing_masks = None):
    all_frames = existing_frames or self.all_frames or self.realsense.get_frames()
    all_masks =  existing_masks or self.seg_masks or self.get_tentacle_masks(all_frames)
    
    filtered_xyzrgb = []
    for serial, frame_obj in all_frames.items():
      color_image = frame_obj["color_image"]
      depth_image = frame_obj["depth_image"]
      height, width, channels = color_image.shape

      mask = all_masks[serial]["masks"][0] if all_frames is not None else np.ones((height, width), dtype=bool)
      x, y = np.where(mask)
      coords = np.column_stack((y, x))
      depth = depth_image[mask != 0]

      # Convert to world coordinates
      rvec, tvec = self.transforms[serial]
      world_coords_seg = p2w.pixel_to_world(
        coords, depth,
        self.realsense.devices[serial][self.realsense.CAMERA_MATRIX_KEY],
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
    filtered_xyzrgb = helpers.FilterDistance(filtered_xyzrgb, self.max_bounds, self.min_bounds)

    xyz_points, rgb_colors = np.split(filtered_xyzrgb, [3], axis=1)

    return xyz_points, rgb_colors
  
  def get_tentacle_masks(self, existing_frames = None):
    whole_finger_seg_model = build_model(self.seg_cfg)
    whole_finger_seg_model.eval()
    DetectionCheckpointer(whole_finger_seg_model).load(self.seg_cfg.MODEL.WEIGHTS)
    metadata = MetadataCatalog.get(self.seg_merged_name)
    class_names = metadata.thing_classes
    
    inference_transform = T.ResizeShortestEdge(
      [self.seg_cfg.INPUT.MIN_SIZE_TEST, self.seg_cfg.INPUT.MIN_SIZE_TEST],
      self.seg_cfg.INPUT.MAX_SIZE_TEST
    )
    
    def run_inference(image):
      height, width = image.shape[:2]
      image = inference_transform.get_transform(image).apply_image(image)
      image = image.astype("float32").transpose(2, 0, 1)
      inputs = {"image": torch.as_tensor(image).cuda(), "height": height, "width": width}
      with torch.no_grad():
        return whole_finger_seg_model([inputs])[0]

    all_frames = existing_frames or self.all_frames or self.realsense.get_frames()
    device_masks = {}
    for serial, frame_obj in all_frames.items():
      masks_data = {}
      
      color_image = frame_obj["color_image"]
      depth_image = frame_obj["depth_image"]

      # Run inference
      outputs = run_inference(color_image)
      instances = outputs["instances"].to("cpu")
      detected_classes = instances.pred_classes.numpy()
      detected_masks = instances.pred_masks.numpy() if instances.has("pred_masks") else None

      # # Apply filters on depth
      # depth_float = depth_image.astype(np.float32)
      # depth_image = cv2.bilateralFilter(depth_float, d=15, sigmaColor=20, sigmaSpace=10)

      masks_data["masks"] = detected_masks
      masks_data["classes"] = detected_classes
      masks_data["color_image"] = color_image
      masks_data["depth_image"] = depth_image
      device_masks[serial] = masks_data
    
    device_masks_copy = copy.deepcopy(device_masks)
    self.seg_masks = device_masks_copy
    return device_masks_copy
  
  def  getTentacleMedialXYZ(self, existing_frames = None, existing_masks = None, use_longest_path = False):
    all_frames = existing_frames or self.all_frames or self.realsense.get_frames()
    all_masks =  existing_masks or self.seg_masks or self.get_tentacle_masks(all_frames)
    combined_xyz = []
    separated_xyz = {}
    for serial, frame_obj in all_frames.items():
      color_image = frame_obj["color_image"]
      depth_image = frame_obj["depth_image"]
      height, width, channels = color_image.shape
      
      # Apply filters on depth
      depth_float = depth_image.astype(np.float32)
      depth_image = cv2.bilateralFilter(depth_float, d=15, sigmaColor=100, sigmaSpace=20)

      mask = all_masks[serial]["masks"][0] if all_frames is not None else np.ones((height, width), dtype=bool)
      skeleton, distance = medial_axis(mask, return_distance=True)
      
      if use_longest_path:
        G = skeleton_to_graph(skeleton)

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
      world_coords_seg = p2w.pixel_to_world(
        coords, depth,
        self.realsense.devices[serial][self.realsense.CAMERA_MATRIX_KEY],
        rvec, tvec
      )

      # Apply alignment correction if available
      if self.alignment_transforms and serial in self.alignment_transforms:
        transform = self.alignment_transforms[serial]
        R = transform[:3, :3]
        t = transform[:3, 3]
        world_coords_seg = world_coords_seg @ R.T + t

      world_coords_seg_copy = copy.deepcopy(world_coords_seg)
      world_coords_seg_copy = helpers.FilterDistance(world_coords_seg_copy, self.max_bounds, self.min_bounds)
      
      combined_xyz.append(world_coords_seg_copy)
      separated_xyz[serial] = world_coords_seg_copy

    combined_xyz = np.vstack(combined_xyz)
    self.all_medial_axis = separated_xyz
    return combined_xyz, separated_xyz

  def getTentacleMedialAdjustment(self, distance_from_top):
    # y = -mx + b
    m = ((self.tentacle_base_width/2)/self.tentacle_length)
    return (m * -1 * distance_from_top) + self.tentacle_base_width/2
  
  def fitMedialAxisToCurve(self, existing_axis_points = None):
    all_medial_axis = existing_axis_points or self.all_medial_axis
    medial_axis_curves = {}
    for serial, medial_axis_xyz in all_medial_axis.items():
      medial_axis_curves[serial] = self.fitPointsToCurve(medial_axis_xyz, num_samples=200)
    
    self.all_medial_axis_curves = medial_axis_curves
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
        fit_func = fit_b_spline_curve
      case _:
        fit_func = fit_polynomial_curve
        
    ordered_xyz = self.order_points_by_distance(xyz, start_at_highest = True)
    
    coeffs_x, coeffs_y, coeffs_z = fit_func(ordered_xyz, num_coeffs)
    curve_points = self.eval_curve(coeffs_x, coeffs_y, coeffs_z, num_samples)
    
    return curve_points, (coeffs_x, coeffs_y, coeffs_z)
  
  def eval_curve(self, poly_x, poly_y, poly_z, n=500):
    u_fine = np.linspace(0, 1, n)
    curve = np.column_stack([
      poly_x(u_fine),
      poly_y(u_fine),
      poly_z(u_fine)
    ])
    return curve
  
  def resampleCurvePoints(self, points, point_dist_lim = 5, length_lim = 240):
    cum_dist = 0
    # coeffs_funcs, curve_points = self.fitPointsToCurve(self.ordered_points, use_arclength_resampling=True)
    curr_index = 1
    for i in range(1, len(points)-1):
      prev_xyz = points[i]
      curr_xyz = points[i+1]
      
      curr_dist = np.linalg.norm(curr_xyz - prev_xyz)
      cum_dist += curr_dist
      if cum_dist >= length_lim or curr_dist > point_dist_lim:
        break
      
      curr_index = i
      
    curve_points, coeffs_funcs = self.fitPointsToCurve(points[:curr_index])
    return curve_points, cum_dist
  
  def compareFittedCurves(self, existing_fitted_curves = None):
    curves = existing_fitted_curves or self.all_medial_axis_curves
    
    fitted_curves= {}
    for serial, curve_data in curves.items():
      curve_points, curve_coeffs = curve_data
      fitted_curves[serial] = curve_points
    unique_pairs = list(combinations(fitted_curves.items(), 2))
    
    compare_res = {}
    for pair in unique_pairs:
      ((serial_1, curve_points_1), (serial_2, curve_points_2)) = pair
      
      L1 = get_curve_length(curve_points_1)
      L2 = get_curve_length(curve_points_2)
      length_lim = min(L1, L2)
      
      resample_1, L1 = self.resampleCurvePoints(curve_points_1, point_dist_lim=100, length_lim=length_lim)
      resample_2, L2 = self.resampleCurvePoints(curve_points_2, point_dist_lim=100, length_lim=length_lim)
      
      squared_errors = np.sum((resample_1 - resample_2) ** 2, axis=1)
      rmse = np.sqrt(np.mean(squared_errors))
      
      compare_res[f"{serial_1}-{serial_2}"] = (rmse, [resample_1, resample_2], length_lim)
    
    return compare_res
  
  def order_points_by_distance(self, points, start_at_highest = False):
    """
    Order points along the tentacle using nearest neighbor approach.
    """
    n = len(points)
    if n == 0:
      return
    
    # vertical (y) axis is inverted so most negative val is highest up
    start_idx = np.argmin([coord[2] for coord in points])
    if not start_at_highest:
      # Start from the point furthest from centroid (likely an end)
      centroid = np.mean(points, axis=0)
      distances = np.linalg.norm(points - centroid, axis=1)
      start_idx = np.argmax(distances)
    
    ordered_indices = [start_idx]
    remaining = set(range(n)) - {start_idx}
    
    # Greedy nearest neighbor ordering
    while remaining:
      current = ordered_indices[-1]
      current_point = points[current]
      
      # Find nearest unvisited point
      min_dist = float('inf')
      nearest = None
      for idx in remaining:
        dist = np.linalg.norm(points[idx] - current_point)
        if dist < min_dist:
          min_dist = dist
          nearest = idx
      
      ordered_indices.append(nearest)
      remaining.remove(nearest)
    
    return points[ordered_indices]
    
  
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
  count = 1
  transforms = defaultdict()
  target_pcd = None
  cumulative_target = None
  cumulative_target_with_color_icp = None
  
  for serial, source_pcd in device_pcds.items():
    print(f"aligning {count}/{len(device_pcds.values())} clouds")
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

def skeleton_to_graph(skel):
  G = nx.Graph()
  h, w = skel.shape

  for y in range(h):
    for x in range(w):
      if not skel[y, x]:
        continue

      for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
          if dy == 0 and dx == 0:
            continue
          yy, xx = y + dy, x + dx
          if 0 <= yy < h and 0 <= xx < w and skel[yy, xx]:
            G.add_edge((y,x), (yy,xx))
  
  return G

def fit_polynomial_curve(xyz, poly_degree=5):
  """
  Fit a 3D polynomial curve x(u), y(u), z(u) using arc-length parameterization.

  Returns:
  - poly_x, poly_y, poly_z: callable polynomial objects (np.poly1d)
  - coeffs_x, coeffs_y, coeffs_z: polynomial coefficient arrays
  """
  # --- 1) Arc-length parameterization ---
  u = compute_arclength_param(xyz)
  x, y, z = xyz[:,0], xyz[:,1], xyz[:,2]

  # --- 2) Fit polynomials ---
  coeffs_x = np.polyfit(u, x, poly_degree)
  coeffs_y = np.polyfit(u, y, poly_degree)
  coeffs_z = np.polyfit(u, z, poly_degree)

  # Convert to callable polynomials
  poly_x = np.poly1d(coeffs_x)
  poly_y = np.poly1d(coeffs_y)
  poly_z = np.poly1d(coeffs_z)

  return poly_x, poly_y, poly_z

def generate_knots(num_ctrl, degree):
  """
  Create the *full* knot vector required by make_lsq_spline.
  """
  # number of internal knots
  n_internal = num_ctrl - degree - 1
  if n_internal < 0:
    raise ValueError("num_ctrl too small for degree")

  # internal knots strictly inside (0,1)
  if n_internal > 0:
    internal = np.linspace(0, 1, n_internal + 2)[1:-1]
  else:
    internal = np.array([])

  # full knot vector
  knots = np.concatenate((
    np.zeros(degree + 1),
    internal,
    np.ones(degree + 1)
  ))
  return knots

def fit_b_spline_curve(xyz, num_ctrl=20, degree=3):
  """
  Fit a 3D B-spline with a fixed number of coefficients.

  Returns:
  - spl_x, spl_y, spl_z : BSpline objects
  - knots
  - control point arrays for x, y, z
  """
  # --- 1) Arc-length parameterization ---
  u = compute_arclength_param(xyz)
  x, y, z = xyz[:,0], xyz[:,1], xyz[:,2]

  # --- 2) Build knot vector ---
  knots = generate_knots(num_ctrl, degree)

  # --- 3) Fit separate LSQ spline for each axis ---
  spl_x = make_lsq_spline(u, x, knots, degree)
  spl_y = make_lsq_spline(u, y, knots, degree)
  spl_z = make_lsq_spline(u, z, knots, degree)

  return spl_x, spl_y, spl_z

def arc_length_param(xyz):
  d = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
  s = np.concatenate([[0], np.cumsum(d)])
  return s / s[-1]   # normalize to [0,1]

def resample_by_arclength(xyz, n=100):
  s = arc_length_param(xyz)
  s_new = np.linspace(0, 1, n)
  return np.vstack([
    np.interp(s_new, s, xyz[:, i])
    for i in range(3)
  ]).T
  
def compute_arclength_param(xyz):
  """
  Compute normalized arc-length parameter u in [0,1] for a 3D point sequence.
  Prevents spirals and drifting in LSQ spline fitting.
  """
  d = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
  u = np.concatenate([[0], np.cumsum(d)])
  u /= u[-1]  # normalize to [0,1]
  return u

def get_curve_length(curve_points):
  """Calculate total arc length of curve."""
  segment_lengths = np.linalg.norm(np.diff(curve_points, axis=0), axis=1)
  return np.sum(segment_lengths)