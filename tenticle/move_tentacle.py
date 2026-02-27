import logging

logging.basicConfig(level=logging.INFO)
import pydantic
import torch, numpy as np, json, cv2, sys, time, os, random
import dynamixel_sdk as dxl
import open3d as o3d
from cares_lib.dynamixel.Servo import Servo, DrivingMode
from collections import defaultdict
import copy
from pathlib import Path
from skimage.morphology import medial_axis
from scipy.optimize import curve_fit
from scipy.interpolate import splprep, splev, make_lsq_spline, BSpline, interp1d
from scipy.signal import find_peaks
from itertools import combinations
import queue
import threading

file_path = Path(__file__).parent.resolve()
from cares_lib.dynamixel.Gripper import Gripper, GripperError
from cares_lib.dynamixel.gripper_configuration import GripperConfig
from TentacleFitting import TentacleFitting as TF
from TentacleFitter_claud import TentacleCurveFitter

def GetRandTentaclePoses(Gripper, min_offset = 0, max_offset = 0):
  print(f"max values: {Gripper.min_values}")
  print(f"min values: {Gripper.max_values}")
  lower_ranges = np.array(Gripper.min_values) + max_offset
  upper_ranges = np.maximum(np.array(Gripper.max_values) - min_offset, lower_ranges)

  # make a (n,) array same size as number of servos of values within each ones min and max range
  unique_numbers = np.array([
    np.random.randint(low, high)
    for low, high in zip(lower_ranges, upper_ranges)
  ])

  # select one of servos to be home position so the tentacle strings dont conflict
  rand_off_servo = random.randint(0, len(upper_ranges)-1)
  unique_numbers[rand_off_servo] = Gripper.home_sequence[0][rand_off_servo]
  
  print(f"random tentacle pose: {unique_numbers}")
  
  servo_amount = []
  for min, max, rand in zip(Gripper.min_values, Gripper.max_values, unique_numbers):
    print(min, max, rand)
    servo_amount.append(1-((rand-min)/(max-min)))

  return tuple(unique_numbers), servo_amount

def SetDriveMode(gripper_obj, drive_mode):
  for servo_id, servo in gripper_obj.servos.items():
    servo.set_driving_mode(drive_mode)

def setDriveTime(gripper_obj, drive_time):
  for servo_id, servo in gripper_obj.servos.items():
    # set servo drive time
    drive_time_b = servo.data_to_bytes(drive_time, servo.addresses["profile_velocity_length"])
    dxl_result = gripper_obj.group_bulk_write.addParam(
      servo.motor_id,
      servo.addresses["profile_velocity"], 
      servo.addresses["profile_velocity_length"],
      drive_time_b
    )
    if not dxl_result:
      error_message = f"Gripper#{1}: Failed to set drive time for Dynamixel#{servo.motor_id}"
      raise ValueError(error_message)
  
  dxl_comm_result = gripper_obj.group_bulk_write.txPacket()
  if dxl_comm_result != dxl.COMM_SUCCESS:
    error_message = f"Gripper#{1}: Failed to send move command to gripper"
    raise ValueError(error_message)
  
  gripper_obj.group_bulk_write.clearParam()


def draw_spheres(points, colors=None, radius=0.02, resolution=20, show=True):
  """
  Draw colored spheres at the given 3D points.

  Args:
    points: (N,3) array-like of xyz coordinates.
    colors: None or (N,3) array-like of RGB floats in [0,1] (one color per point).
      If None, spheres will be blue.
    radius: sphere radius (float).
    resolution: sphere mesh resolution (the higher, the smoother).
    show: if True, call o3d.visualization.draw_geometries at the end.

  Returns:
    List of TriangleMesh objects (one mesh per sphere).
  """
  points = np.asarray(points)
  assert points.ndim == 2 and points.shape[1] == 3

  if colors is None:
    colors = np.tile(np.array([0.0, 0.5, 1.0], dtype=float), (points.shape[0], 1))
  else:
    colors = np.asarray(colors)
    assert colors.shape[0] == points.shape[0] and colors.shape[1] == 3

  # create a base sphere mesh once
  base = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=resolution)
  base.compute_vertex_normals()

  meshes = []
  for p, c in zip(points, colors):
    m = copy.deepcopy(base)      # clone the base sphere
    m.translate(p)               # move to the point
    m.paint_uniform_color(c.tolist())
    meshes.append(m)

  if show:
    o3d.visualization.draw_geometries(meshes)

  return meshes

def translate_meshes(mesh_list, translation_vector):
  """
  Applies a translation to all meshes in a list.

  Args:
    mesh_list: A list of open3d.geometry.TriangleMesh objects.
    translation_vector: A 3D numpy array or list [x, y, z].

  Returns:
    A new list of translated open3d.geometry.TriangleMesh objects.
  """
  translated_list = []
  for mesh in mesh_list:
    # It's good practice to work on a deep copy if you want to keep
    # the original meshes unchanged.
    mesh_t = copy.deepcopy(mesh)
    mesh_t.translate(translation_vector)
    translated_list.append(mesh_t)
  return translated_list

# Define mathematical function for curve fitting
def curve_func(xy, a, b, c, d, e, f):
  x, y = xy
  return a + b*x + c*y + d*x**2 + e*y**2 + f*x*y

def compute_arclength_param(xyz):
  """
  Compute normalized arc-length parameter u in [0,1] for a 3D point sequence.
  Prevents spirals and drifting in LSQ spline fitting.
  """
  d = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
  u = np.concatenate([[0], np.cumsum(d)])
  u /= u[-1]  # normalize to [0,1]
  return u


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

def fit_spline_fixed_coeff(xyz, num_ctrl=20, degree=3):
  """
  Fit a 3D B-spline with a fixed number of coefficients.

  Returns:
  - spl_x, spl_y, spl_z : BSpline objects
  - knots
  - control point arrays for x, y, z
  """
  # --- 1) Arc-length parameterization ---
  print(xyz.shape)
  u = compute_arclength_param(xyz)
  x, y, z = xyz[:,0], xyz[:,1], xyz[:,2]

  # --- 2) Build knot vector ---
  knots = generate_knots(num_ctrl, degree)

  # --- 3) Fit separate LSQ spline for each axis ---
  spl_x = make_lsq_spline(u, x, knots, degree)
  spl_y = make_lsq_spline(u, y, knots, degree)
  spl_z = make_lsq_spline(u, z, knots, degree)

  return spl_x, spl_y, spl_z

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
  
def arclength_rmse(polyA, polyB):
  A = resample_by_arclength(eval_curve(polyA))
  B = resample_by_arclength(eval_curve(polyB))
  return np.sqrt(np.mean(np.linalg.norm(A - B, axis=1)**2))

def eval_curve(poly_x, poly_y, poly_z, n=500):
  u_fine = np.linspace(0, 1, n)
  curve = np.column_stack([
    poly_x(u_fine),
    poly_y(u_fine),
    poly_z(u_fine)
  ])
  return curve

def get_spline_coeff_vector(spl_x, spl_y, spl_z):
  """
  Flatten spline coefficients into a single vector for ML purposes.
  Coefficient length is fixed by design.
  """
  return np.concatenate([spl_x.c, spl_y.c, spl_z.c])

def curve_point_to_mid(val, radius = 7.35, length = 240):
  # y = -mx + b
  m = radius/length
  return -1*m*val + radius

MIDPOINT_OFFSET = {
  '211422062075': (0, -1),
  '211222063916': (1, 1),
}

def euclidean_distance_3d_numpy(point1, point2):
  """
  Calculates the Euclidean distance between two 3D points using NumPy.

  Args:
    point1 (np.array or list): A NumPy array or list representing the first point (x1, y1, z1).
    point2 (np.array or list): A NumPy array or list representing the second point (x2, y2, z2).

  Returns:
    float: The Euclidean distance between the two points.
  """
  p1_array = np.array(point1)
  p2_array = np.array(point2)
  
  distance = np.linalg.norm(p1_array - p2_array)
  return distance

def get_curve_length(curve):
  """Calculate total arc length of curve."""
  segment_lengths = np.linalg.norm(np.diff(curve, axis=0), axis=1)
  return np.sum(segment_lengths)

def compare_curve_pair(curve_1, curve_2):
  L1 = get_curve_length(curve_1)
  L2 = get_curve_length(curve_2)
  
  length_lim = min(L1, L2)
  
  resample_1, _ = tentacle_fit.resampleCurvePoints(curve_1, point_dist_lim=100, length_lim=length_lim)
  resample_2, _ = tentacle_fit.resampleCurvePoints(curve_2, point_dist_lim=100, length_lim=length_lim)
  
  L1 = get_curve_length(resample_1)
  L2 = get_curve_length(resample_2)
  print("AFTER")
  print(f"L1: {L1}\nL2: {L2}")
  
  squared_errors = np.sum((resample_1 - resample_2) ** 2, axis=1)
  rmse = np.sqrt(np.mean(squared_errors))
  
def removeGrooves(serial, xyz_points):
  axis_index, offset_direction = MIDPOINT_OFFSET[serial]
  peaks_indices, _ = find_peaks(xyz_points[:, axis_index])
  
  result = xyz_points.copy()

  for i0, i1 in zip(peaks_indices[:-1], peaks_indices[1:]):
    v0 = xyz_points[i0]
    v1 = xyz_points[i1]

    x = np.arange(i0, i1 + 1)
    result[i0:i1 + 1] = np.linspace(v0, v1, len(x))
  
  return result

def average_curves(curves, num_points=None):
    """
    Average multiple 3D curves into a single representative curve.
    
    Parameters:
    -----------
    curves : list of np.ndarray
        List of arrays, each with shape (n_i, 3) representing 3D points
    num_points : int, optional
        Number of points in the output curve. If None, uses the maximum
        number of points from input curves.
    
    Returns:
    --------
    np.ndarray
        Averaged curve with shape (num_points, 3)
    
    Example:
    --------
    >>> curve1 = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
    >>> curve2 = np.array([[0, 0.5, 0], [1, 1.5, 1], [2, 2.5, 2]])
    >>> avg = average_curves([curve1, curve2])
    """
    if not curves:
        raise ValueError("At least one curve must be provided")
    
    # Determine output length
    if num_points is None:
        num_points = max(len(c) for c in curves)
    
    # Resample all curves to same length
    resampled = []
    for curve in curves:
        if len(curve) < 2:
            raise ValueError("Each curve must have at least 2 points")
        
        # Parameterize by arc length approximation (index-based)
        t_original = np.linspace(0, 1, len(curve))
        t_new = np.linspace(0, 1, num_points)
        
        # Interpolate each dimension
        interpolator = interp1d(t_original, curve, axis=0, kind='linear')
        resampled_curve = interpolator(t_new)
        resampled.append(resampled_curve)
    
    # Average across all curves
    resampled = np.array(resampled)  # Shape: (n_curves, num_points, 3)
    averaged = np.mean(resampled, axis=0)  # Shape: (num_points, 3)
    
    return averaged
  
# ---------- Non-blocking visualization ----------
class Open3DVisualizer:
  def __init__(self):
    self.vis_queue = queue.Queue(maxsize=1)
    self.running = True
    self.thread = threading.Thread(target=self._visualization_loop, daemon=True)
    self.thread.start()
  
  def _visualization_loop(self):
    """Run in separate thread to avoid blocking main loop"""
    while self.running:
      try:
        data = self.vis_queue.get(timeout=0.1)
        if data is not None:
          transforms, aligned_models, pcd = data
          axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
          all_items = list(aligned_models) + [pcd, axis]
          
          # Non-blocking visualization with timeout
          vis = o3d.visualization.Visualizer()
          vis.create_window(window_name="Finger Alignment", visible=True)
          for item in all_items:
            vis.add_geometry(item)
          
          # Update for a short time then close
          for _ in range(10):  # Show for ~1 second
            vis.poll_events()
            vis.update_renderer()
            time.sleep(0.1)
          vis.destroy_window()
      except queue.Empty:
        continue
      except Exception as e:
        print(f"Visualization error: {e}")
  
  def show(self, transforms, aligned_models, pcd):
    """Non-blocking - just queue the data"""
    try:
      # Replace old data if queue is full
      if self.vis_queue.full():
        self.vis_queue.get_nowait()
      self.vis_queue.put_nowait((transforms, aligned_models, pcd))
    except:
      pass
  
  def stop(self):
    self.running = False
    self.thread.join(timeout=1.0)

def main(gripper_config):
  options = [
    "random move",
    "get tentacle path (medial cloud)",
    "get tentacle path (point cloud)",
    "get tentacle path (make_lsq_spline)",
    "get tentacle path (make_lsq_spline + arc-length-para)",
    "claud fitter 1",
    "claud fitter 1 (cumulative xyz)",
    "limit curl + longest path",
    "B-spline vs polynomial",
    "view full point cloud",
    "validate fitted centerpath (direct pairwise)",
    "validate fitted centerpath (Arc-length reparameterization)",
    "validate fitted centerpath (custom resampling)",
    "validate fitted centerpath (overlap distance resampling)",
    "test equal width tentacle",
    "worse case servo pairs",
    "fit plane and error",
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
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1000)

      while True:
        gripper.move(GetRandTentaclePoses(gripper))
        time.sleep(0.05)
        gripper.home()
        time.sleep(0.05)

        if cv2.waitKey(1) & 0xFF == ord('q'):
          break
    
    case 2:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1000)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()

      gripper.home()
      time.sleep(0.05)
      
      while True:
        gripper.move(GetRandTentaclePoses(gripper))
        time.sleep(0.05)

        all_frames = tentacle_fit.realsense.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks(existing_frames=all_frames)

        xyz, rgb = tentacle_fit.get_segment_xyzrgb(existing_frames=all_frames, existing_masks=masks_data)
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(existing_frames=all_frames, existing_masks=masks_data)
        N = len(all_medial_xyz)
        medial_rgb = o3d.utility.Vector3dVector([[0, 0, 1] for _ in range(N)]) # Blue points
        colors = [
          [i / (N - 1),        # R goes 0 → 1
          0,                 
          1 - i / (N - 1)]    # B goes 1 → 0
          for i in range(N)
        ]
        colors = o3d.utility.Vector3dVector(colors)
        medial_meshs = draw_spheres(all_medial_xyz, colors, show=False, radius=1)

        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
        all_items = [pcd, axis] + medial_meshs
        o3d.visualization.draw_geometries(all_items)

        gripper.home()
        time.sleep(0.05)

    case 3:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 2000)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()

      gripper.home()
      time.sleep(0.05)
      
      while True:
        gripper.move(GetRandTentaclePoses(gripper))
        time.sleep(0.05)

        all_frames = tentacle_fit.realsense.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks(existing_frames=all_frames)

        xyz, rgb = tentacle_fit.get_segment_xyzrgb(existing_frames=all_frames, existing_masks=masks_data)
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(existing_frames=all_frames, existing_masks=masks_data)
        
        fitted_planes = {}
        for serial, xyz in medial_xyz_obj.items():
          # x, y, z = np.split(xyz, 3, axis=1)
          x, y, z = xyz[:,0], xyz[:,1], xyz[:,2]
          tck, u = splprep([x, y, z], s=0.01, k=3)  # >0 smooths
          u_fine = np.linspace(0,1,len(x))
          x_new, y_new, z_new = splev(u_fine, tck)
          curve = np.vstack((x_new, y_new, z_new)).T

          colors = o3d.utility.Vector3dVector([[1, 0, 0] for _ in range(len(curve))]) # Blue points
          curve_meshs = draw_spheres(curve, colors, show=False, radius=1)

          fitted_planes[serial] = curve_meshs

        count = 1
        medial_meshs_array = []
        curve_meshs_array = []
        other_pcd = []
        for serial, curve_meshs in fitted_planes.items():
          medial_rgb = o3d.utility.Vector3dVector([[0, 1, 0] for _ in range(len(medial_xyz_obj[serial]))]) # Blue points
          medial_meshs = draw_spheres(medial_xyz_obj[serial], medial_rgb, show=False, radius=0.5)

          x_offset = count*250
          curve_meshs = translate_meshes(curve_meshs, (x_offset, 0, 0))
          medial_meshs = translate_meshes(medial_meshs, (x_offset, 0, 0))

          pcd_copy = copy.deepcopy(pcd)
          pcd_copy.translate((x_offset, 0, 0))
          other_pcd.append(pcd_copy)

          curve_meshs_array += curve_meshs
          medial_meshs_array += medial_meshs
          count += 1

        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
        # all_items = list(aligned_models) + [pcd, axis] + [test_point_cloud, line_set]
        # all_items = [pcd, axis] + medial_meshs + list(fitted_planes.values())
        all_items = [pcd, axis] + medial_meshs_array + curve_meshs_array + other_pcd
        o3d.visualization.draw_geometries(all_items)

        gripper.home()
        time.sleep(0.05)

    case 4:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()

      gripper.home()
      time.sleep(0.05)
      
      while True:
        gripper.move(GetRandTentaclePoses(gripper))
        time.sleep(0.05)

        all_frames = tentacle_fit.realsense.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks(existing_frames=all_frames)

        xyz, rgb = tentacle_fit.get_segment_xyzrgb(existing_frames=all_frames, existing_masks=masks_data)
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(existing_frames=all_frames, existing_masks=masks_data)
        
        fitted_planes = {}
        for serial, xyz in medial_xyz_obj.items():
          # x, y, z = np.split(xyz, 3, axis=1)
          x, y, z = xyz[:,0], xyz[:,1], xyz[:,2]
          N = len(x)
          t = np.linspace(0, 1, N)

          k = 3  # cubic
          num_internal_knots = 3  # smaller = fewer coefficients, smoother
          t_internal = np.linspace(0,1,num_internal_knots+2)[1:-1]

          # Full knot vector (clamped)
          knots = np.r_[ np.zeros(k+1), t_internal, np.ones(k+1) ]

          # Fit spline
          spl_x = make_lsq_spline(t, x, knots, k)
          spl_y = make_lsq_spline(t, y, knots, k)
          spl_z = make_lsq_spline(t, z, knots, k)

          t_fine = np.linspace(0, 1, 200)
          curve = np.column_stack([
            spl_x(t_fine),
            spl_y(t_fine),
            spl_z(t_fine)
          ])

          colors = o3d.utility.Vector3dVector([[1, 0, 0] for _ in range(len(curve))]) # Blue points
          curve_meshs = draw_spheres(curve, colors, show=False, radius=1)

          fitted_planes[serial] = curve_meshs

        count = 1
        medial_meshs_array = []
        curve_meshs_array = []
        other_pcd = []
        for serial, curve_meshs in fitted_planes.items():
          medial_rgb = o3d.utility.Vector3dVector([[0, 1, 0] for _ in range(len(medial_xyz_obj[serial]))]) # Blue points
          medial_meshs = draw_spheres(medial_xyz_obj[serial], medial_rgb, show=False, radius=0.5)

          x_offset = count*250
          curve_meshs = translate_meshes(curve_meshs, (x_offset, 0, 0))
          medial_meshs = translate_meshes(medial_meshs, (x_offset, 0, 0))

          pcd_copy = copy.deepcopy(pcd)
          pcd_copy.translate((x_offset, 0, 0))
          other_pcd.append(pcd_copy)

          curve_meshs_array += curve_meshs
          medial_meshs_array += medial_meshs
          count += 1

        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
        # all_items = list(aligned_models) + [pcd, axis] + [test_point_cloud, line_set]
        # all_items = [pcd, axis] + medial_meshs + list(fitted_planes.values())
        all_items = [pcd, axis] + medial_meshs_array + curve_meshs_array + other_pcd
        o3d.visualization.draw_geometries(all_items)

        gripper.home()
        time.sleep(0.05)

    case 5:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()

      gripper.home()
      time.sleep(0.05)
      
      while True:
        gripper.move(GetRandTentaclePoses(gripper))
        time.sleep(0.05)

        all_frames = tentacle_fit.realsense.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks(existing_frames=all_frames)

        xyz, rgb = tentacle_fit.get_segment_xyzrgb(existing_frames=all_frames, existing_masks=masks_data)
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(existing_frames=all_frames, existing_masks=masks_data)
        
        fitted_planes = {}
        for serial, xyz in medial_xyz_obj.items():
          # x, y, z = np.split(xyz, 3, axis=1)
          # x, y, z = xyz[:,0], xyz[:,1], xyz[:,2]
          spl_x, spl_y, spl_z, knots = fit_spline_fixed_coeff(xyz, num_ctrl=15)

          curve = eval_spline(spl_x, spl_y, spl_z, num_samples=150)

          colors = o3d.utility.Vector3dVector([[1, 0, 0] for _ in range(len(curve))]) # Blue points
          curve_meshs = draw_spheres(curve, colors, show=False, radius=1)

          fitted_planes[serial] = curve_meshs

        count = 1
        medial_meshs_array = []
        curve_meshs_array = []
        other_pcd = []
        for serial, curve_meshs in fitted_planes.items():
          medial_rgb = o3d.utility.Vector3dVector([[0, 1, 0] for _ in range(len(medial_xyz_obj[serial]))]) # Blue points
          medial_meshs = draw_spheres(medial_xyz_obj[serial], medial_rgb, show=False, radius=0.5)

          x_offset = count*250
          curve_meshs = translate_meshes(curve_meshs, (x_offset, 0, 0))
          medial_meshs = translate_meshes(medial_meshs, (x_offset, 0, 0))

          pcd_copy = copy.deepcopy(pcd)
          pcd_copy.translate((x_offset, 0, 0))
          other_pcd.append(pcd_copy)

          curve_meshs_array += curve_meshs
          medial_meshs_array += medial_meshs
          count += 1

        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
        # all_items = list(aligned_models) + [pcd, axis] + [test_point_cloud, line_set]
        # all_items = [pcd, axis] + medial_meshs + list(fitted_planes.values())
        all_items = [pcd, axis] + medial_meshs_array + curve_meshs_array + other_pcd
        o3d.visualization.draw_geometries(all_items)

        gripper.home()
        time.sleep(0.05)
    
    case 6:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()

      gripper.home()
      time.sleep(0.05)
      
      while True:
        gripper.move(GetRandTentaclePoses(gripper))
        time.sleep(0.05)

        all_frames = tentacle_fit.realsense.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks(existing_frames=all_frames)

        xyz, rgb = tentacle_fit.get_segment_xyzrgb(existing_frames=all_frames, existing_masks=masks_data)
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(existing_frames=all_frames, existing_masks=masks_data)
        
        fitted_planes = {}
        for serial, xyz in medial_xyz_obj.items():
          # x, y, z = np.split(xyz, 3, axis=1)
          # x, y, z = xyz[:,0], xyz[:,1], xyz[:,2]
          # Create fitter and process
          fitter = TentacleCurveFitter(xyz)
          fitter.order_points_by_distance()  # Orders along tentacle path
          fitter.filter_outliers(
            threshold_distance=5,   # Remove points >0.15 units away
            use_statistical=False,
            iterations=2               # Apply twice for aggressive cleaning
          )
          # fitter.visualize_outlier_filtering()
          params = fitter.fit_bspline(
            smoothing=0.1,
            degree=3,
            num_control_points=25,
            
            # 2-pass filtering controls:
            two_pass_filtering=True,        # Enable/disable 2-pass
            max_jump_distance=None          # Auto or manual threshold
          )

          # Visualize
          fitter.visualize_with_open3d()

        gripper.home()
        time.sleep(0.05)
    
    case 7:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()

      gripper.home()
      time.sleep(0.05)
      
      while True:
        gripper.move(GetRandTentaclePoses(gripper))
        time.sleep(0.05)

        all_frames = tentacle_fit.realsense.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks(existing_frames=all_frames)

        xyz, rgb = tentacle_fit.get_segment_xyzrgb(existing_frames=all_frames, existing_masks=masks_data)
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(existing_frames=all_frames, existing_masks=masks_data)
        
        fitted_planes = {}
        cumulative_medial_xyz = []
        for serial, xyz in medial_xyz_obj.items():
          cumulative_medial_xyz.append(xyz)
        
        cumulative_medial_xyz = np.concatenate(cumulative_medial_xyz, axis=0)

        fitter = TentacleCurveFitter(cumulative_medial_xyz)
        fitter.order_points_by_distance()  # Orders along tentacle path
        fitter.filter_outliers(
          threshold_distance=5,   # Remove points >0.15 units away
          use_statistical=False,
          iterations=2               # Apply twice for aggressive cleaning
        )
        # fitter.visualize_outlier_filtering()
        params = fitter.fit_bspline(
          smoothing=0.1,
          degree=3,
          num_control_points=25,
          
          # 2-pass filtering controls:
          two_pass_filtering=True,        # Enable/disable 2-pass
          max_jump_distance=None          # Auto or manual threshold
        )

        # Visualize
        fitter.visualize_with_open3d()

        gripper.home()
        time.sleep(0.05)
        
    case 8:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()

      gripper.home()
      time.sleep(0.05)
      
      while True:
        gripper.move(GetRandTentaclePoses(gripper, max_offset=500))
        time.sleep(0.05)

        all_frames = tentacle_fit.realsense.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks(existing_frames=all_frames)

        xyz, rgb = tentacle_fit.get_segment_xyzrgb(existing_frames=all_frames, existing_masks=masks_data)
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(existing_frames=all_frames, existing_masks=masks_data, use_longest_path=True)
        
        fitted_planes = {}
        cumulative_medial_xyz = []
        for serial, xyz in medial_xyz_obj.items():
          cumulative_medial_xyz.append(xyz)
        
        cumulative_medial_xyz = np.concatenate(cumulative_medial_xyz, axis=0)

        fitter = TentacleCurveFitter(cumulative_medial_xyz)
        fitter.order_points_by_distance()  # Orders along tentacle path
        fitter.filter_outliers(
          threshold_distance=5,   # Remove points >0.15 units away
          use_statistical=False,
          iterations=2               # Apply twice for aggressive cleaning
        )
        # fitter.visualize_outlier_filtering()
        params = fitter.fit_bspline(
          smoothing=0.1,
          degree=3,
          num_control_points=25,
          
          # 2-pass filtering controls:
          two_pass_filtering=True,        # Enable/disable 2-pass
          max_jump_distance=None          # Auto or manual threshold
        )

        # # Visualize
        # fitter.visualize_with_open3d()
        
        medial_meshs_array = []
        fitted_curves = {}
        for serial, xyz in medial_xyz_obj.items():
          data = defaultdict(list)
          
          fitter = TentacleCurveFitter(xyz)
          fitter.order_points_by_distance()  # Orders along tentacle path
          data["fitter_obj"] = fitter
          
          N = len(fitter.ordered_points)
          colors = [
            [i / (N - 1),        # R goes 0 → 1
            0,                 
            1 - i / (N - 1)]    # B goes 1 → 0
            for i in range(N)
          ]
          medial_rgb = o3d.utility.Vector3dVector(colors) # Blue points
          medial_meshs = draw_spheres(fitter.ordered_points, medial_rgb, show=False, radius=0.5)
          medial_meshs_array += medial_meshs
          data["medial_meshs"] += medial_meshs
          fitted_curves[serial] = data

        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
        all_items = [pcd, axis] + medial_meshs_array
        o3d.visualization.draw_geometries(all_items)
        
        gripper.home()
        time.sleep(0.05)
        
    case 9:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()

      gripper.home()
      time.sleep(0.05)
      
      while True:
        gripper.move(GetRandTentaclePoses(gripper))
        time.sleep(0.05)

        all_frames = tentacle_fit.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks()

        xyz, rgb = tentacle_fit.get_segment_xyzrgb()
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(existing_frames=all_frames, existing_masks=masks_data, use_longest_path=True)
        
        cam_count = 1
        medial_meshs_array = []
        curve_meshs_array = []
        other_pcd = []
        
        fitted_curves = defaultdict(lambda:defaultdict())
        for serial, xyz in medial_xyz_obj.items():
          fitter = TentacleCurveFitter(xyz)
          fitter.order_points_by_distance(start_at_highest=True)  # Orders along tentacle path
          # print(f"ordered vertial distance: {[coord[2] for coord in fitter.ordered_points]}")
          fitter.filter_outliers(
            threshold_distance=5,   # Remove points >0.15 units away
            use_statistical=False,
            iterations=2               # Apply twice for aggressive cleaning
          )
          
          # longest medial path
          N = len(fitter.ordered_points)
          colors = [
            [i / (N - 1),        # R goes 0 → 1
            0,                 
            1 - i / (N - 1)]    # B goes 1 → 0
            for i in range(N)
          ]
          # colors = o3d.utility.Vector3dVector(colors)
          medial_rgb = o3d.utility.Vector3dVector(colors)
          # medial_rgb = o3d.utility.Vector3dVector([[0, 1, 0] for _ in range(len(medial_xyz_obj[serial]))]) # Blue points
          medial_meshs = draw_spheres(fitter.ordered_points, medial_rgb, show=False, radius=0.5)
          
          num_coeffs = 8          
          num_samples = 150
          fit_types = {
            "b_spline": {
              "func": fit_spline_fixed_coeff,
            },
            "poly": {
              "func": fit_polynomial_curve,
            },
          }
          
          for fit_type_count, curve_fit_func in enumerate(fit_types.values()):
            coeffs_x, coeffs_y, coeffs_z = curve_fit_func['func'](fitter.ordered_points, num_coeffs)
            curve_points = eval_curve(coeffs_x, coeffs_y, coeffs_z, num_samples)
            
            # offset spline to center of tentacle
            axis_index, offset_direction = MIDPOINT_OFFSET[serial]
            curr_curve_length = 0
            adjusted_curve = []
            for coord_index, coord in enumerate(curve_points):
              coord_copy = copy.deepcopy(coord)
              if coord_index > 0:
                curr_curve_length += euclidean_distance_3d_numpy(curve_points[coord_index-1], coord_copy)
              # coord_copy[axis_index] = coord_copy[axis_index] + offset_direction * curve_point_to_mid(curr_curve_length, radius=12)
              coord_copy[axis_index] = coord_copy[axis_index] + offset_direction * 15
              adjusted_curve.append(coord_copy)
            curve_points = adjusted_curve
            
            curve_color = [0, 0, 0]
            curve_color[fit_type_count] = 1
            curve_color = o3d.utility.Vector3dVector([curve_color for _ in range(len(curve_points))])
            curve_meshs = draw_spheres(curve_points, curve_color, show=False, radius=1)
            
            x_offset = cam_count*200
            y_offset = (fit_type_count+1)*100
            
            curve_meshs = translate_meshes(curve_meshs, (x_offset, y_offset, 0))
            
            # dup and also translate
            medial_meshs_copy = copy.deepcopy(medial_meshs)
            medial_meshs_copy = translate_meshes(medial_meshs_copy, (x_offset, y_offset, 0))
            pcd_copy = copy.deepcopy(pcd)
            pcd_copy.translate((x_offset, y_offset, 0))
            
            curve_meshs_array += curve_meshs
            medial_meshs_array += medial_meshs_copy
            other_pcd.append(pcd_copy)

          cam_count += 1

        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
        all_items = [axis] + medial_meshs_array + curve_meshs_array + other_pcd
        # all_items = [pcd, axis] + medial_meshs_array + other_pcd
        o3d.visualization.draw_geometries(all_items)

        gripper.home()
        time.sleep(0.05)
    
    case 10:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()
      pcd = tentacle_fit.aligned_pcd

      gripper.home()
      time.sleep(0.05)
      
      # Define min and max bounds for the box
      min_bound = np.array([-100,30,-290])
      max_bound = np.array([360,320,-30])
      
      # Create the bounding box
      pcd_bound = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
      pcd = pcd.crop(pcd_bound)
      
      axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
      all_items = [pcd, axis]
      o3d.visualization.draw_geometries(all_items)
    
    case 11:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()

      gripper.home()
      time.sleep(0.05)
      
      while True:
        gripper.move(GetRandTentaclePoses(gripper, max_offset=800))
        time.sleep(0.05)

        all_frames = tentacle_fit.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks()
        
        xyz, rgb = tentacle_fit.get_segment_xyzrgb()
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(use_longest_path=True)
        
        cam_count = 0
        medial_meshs_array = []
        curve_meshs_array = []
        curve_points_arrays = []
        num_coeffs = 8          
        num_samples = 100
        for serial, xyz in medial_xyz_obj.items():
          fitter = TentacleCurveFitter(xyz)
          fitter.order_points_by_distance(start_at_highest=True)  # Orders along tentacle path
          # print(f"ordered vertial distance: {[coord[2] for coord in fitter.ordered_points]}")
          fitter.filter_outliers(
            threshold_distance=5,   # Remove points >0.15 units away
            use_statistical=False,
            iterations=2               # Apply twice for aggressive cleaning
          )
          
          coeffs_x, coeffs_y, coeffs_z = fit_polynomial_curve(fitter.ordered_points, num_coeffs)
          # coeffs_x, coeffs_y, coeffs_z = fit_spline_fixed_coeff(fitter.ordered_points, num_coeffs)
          
          curve_points = eval_curve(coeffs_x, coeffs_y, coeffs_z, num_samples)
          curve_points_arrays.append(copy.deepcopy(curve_points))
          
          # offset spline to center of tentacle
          axis_index, offset_direction = MIDPOINT_OFFSET[serial]
          curr_curve_length = 0
          adjusted_curve = []
          for coord_index, coord in enumerate(curve_points):
            coord_copy = copy.deepcopy(coord)
            if coord_index > 0:
              curr_curve_length += euclidean_distance_3d_numpy(curve_points[coord_index-1], coord_copy)
            coord_copy[axis_index] = coord_copy[axis_index] + offset_direction * curve_point_to_mid(curr_curve_length, radius=12)
            adjusted_curve.append(coord_copy)
          curve_points = adjusted_curve
          
          color = [0, 0, 0]
          color[cam_count] = 1
          curve_color = o3d.utility.Vector3dVector([color for _ in range(len(curve_points))])
          medial_color = o3d.utility.Vector3dVector([color for _ in range(len(fitter.ordered_points))])
          curve_meshs = draw_spheres(curve_points, curve_color, show=False, radius=1)
          medial_meshs = draw_spheres(fitter.ordered_points, medial_color, show=False, radius=0.5)
          
          curve_meshs_array += curve_meshs
          medial_meshs_array += medial_meshs
          
          euclidean_distance_3d_numpy(curve_points[coord_index-1], coord_copy)
          
          cam_count += 1
          
        stacked_curve_arrays = np.stack(curve_points_arrays, axis=0)
        num_arrays = stacked_curve_arrays.shape[0]
        # add init a empty axis ready to form grid
        # [
        #   [ array0 ]
        #   [ array1 ]   and    [ array0  array1  array2  ... ]
        #   [ array2 ]
        #       ...
        # ]

        #       A        B        C
        # A     A-A      A-B      A-C
        # B     B-A      B-B      B-C
        # C     C-A      C-B      C-C
        A = stacked_curve_arrays[:, None]      # (x,1,n,3)
        B = stacked_curve_arrays[None, :]      # (1,x,n,3)
        diffs = np.array([A,B])              # (x,x,n,3)
        
        # euclidean distance
        dists = np.linalg.norm(diffs, axis=-1)  # → (x,x,n)
        
        # unique pairwise operations is only top corner of the grid 
        # [[False, True,  True ],
        # [False, False, True ],
        # [False, False, False]]
        # 
        # create mask of this and flatten down to (num_pairs, 3) shape
        unique_diff_mask = np.triu(np.ones((num_arrays, num_arrays), dtype=bool), k=1)
        
        unique_diffs = dists[unique_diff_mask]
        print(f"unique diffs shape: {unique_diffs.shape}")
        print(f"unique diffs: {unique_diffs}")

        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
        all_items = [pcd, axis] + medial_meshs_array + curve_meshs_array
        # all_items = [pcd, axis] + medial_meshs_array 
        o3d.visualization.draw_geometries(all_items)

        gripper.home()
        time.sleep(0.05)
    
    case 12:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()

      gripper.home()
      time.sleep(0.05)
      
      while True:
        # gripper.move(GetRandTentaclePoses(gripper, max_offset=800))
        # time.sleep(0.05)

        all_frames = tentacle_fit.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks()
        
        xyz, rgb = tentacle_fit.get_segment_xyzrgb()
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(use_longest_path=True)
        
        cam_count = 0
        num_coeffs = 8          
        num_samples = 100
        medial_meshs_array = []
        curve_meshs_array = []
        fitted_curve_data = {}
        for serial, xyz in medial_xyz_obj.items():
          fitter = TentacleCurveFitter(xyz)
          fitter.order_points_by_distance(start_at_highest=True)  # Orders along tentacle path
          # print(f"ordered vertial distance: {[coord[2] for coord in fitter.ordered_points]}")
          fitter.filter_outliers(
            threshold_distance=5,   # Remove points >0.15 units away
            use_statistical=False,
            iterations=2               # Apply twice for aggressive cleaning
          )
          
          coeffs_x, coeffs_y, coeffs_z = fit_polynomial_curve(fitter.ordered_points, num_coeffs)
          curve_points = eval_curve(coeffs_x, coeffs_y, coeffs_z, num_samples)
          
          # offset spline to center of tentacle
          axis_index, offset_direction = MIDPOINT_OFFSET[serial]
          curr_curve_length = 0
          adjusted_curve = []
          for coord_index, coord in enumerate(curve_points):
            coord_copy = copy.deepcopy(coord)
            if coord_index > 0:
              curr_curve_length += euclidean_distance_3d_numpy(curve_points[coord_index-1], coord_copy)
            coord_copy[axis_index] = coord_copy[axis_index] + offset_direction * curve_point_to_mid(curr_curve_length, radius=11, length=200)
            adjusted_curve.append(coord_copy)
          curve_points = adjusted_curve
          
          color = [0, 0, 0]
          color[cam_count] = 1
          curve_color = o3d.utility.Vector3dVector([color for _ in range(len(curve_points))])
          medial_color = o3d.utility.Vector3dVector([color for _ in range(len(fitter.ordered_points))])
          curve_meshs = draw_spheres(curve_points, curve_color, show=False, radius=1)
          medial_meshs = draw_spheres(fitter.ordered_points, medial_color, show=False, radius=0.5)
          
          curve_meshs_array += curve_meshs
          medial_meshs_array += medial_meshs
          
          curve_points, coeffs_funcs = tentacle_fit.fitPointsToCurve(fitter.ordered_points, use_arclength_resampling=True)
          fitted_curve_data[serial] = curve_points
          
          cam_count += 1

        unique_pairs = list(combinations(list(fitted_curve_data.values()), 2))
        
        for pair in unique_pairs:
          arclength_rmse =  np.sqrt(np.mean(np.linalg.norm(pair[0] - pair[1], axis=1)**2))
          print(f"arclength rmse: {arclength_rmse}")
        
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
        all_items = [pcd, axis] + medial_meshs_array + curve_meshs_array
        o3d.visualization.draw_geometries(all_items)

        gripper.home()
        time.sleep(0.05)
        
    case 13:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()
      
      while True:
        # gripper.home()
        # time.sleep(0.05)
        # gripper.move(GetRandTentaclePoses(gripper, max_offset=800))
        # time.sleep(0.05)

        all_frames = tentacle_fit.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks()
        
        xyz, rgb = tentacle_fit.get_segment_xyzrgb()
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(use_longest_path=True)
        
        cam_count = 0
        num_coeffs = 8          
        num_samples = 100
        
        fitted_curves= []
        
        smallest_dist = 240
        for serial, xyz in medial_xyz_obj.items():
          fitter = TentacleCurveFitter(xyz)
          fitter.order_points_by_distance(start_at_highest=True)  # Orders along tentacle path
          # print(f"ordered vertial distance: {[coord[2] for coord in fitter.ordered_points]}")
          # fitter.filter_outliers(
          #   threshold_distance=5,   # Remove points >0.15 units away
          #   use_statistical=False,
          #   iterations=2               # Apply twice for aggressive cleaning
          # )
          
          coeffs_x, coeffs_y, coeffs_z = fit_polynomial_curve(fitter.ordered_points, num_coeffs)
          curve_points = eval_curve(coeffs_x, coeffs_y, coeffs_z, num_samples)
          
          # offset spline to center of tentacle
          axis_index, offset_direction = MIDPOINT_OFFSET[serial]
          curr_curve_length = 0
          adjusted_curve = []
          for coord_index, coord in enumerate(curve_points):
            coord_copy = copy.deepcopy(coord)
            if coord_index > 0:
              curr_curve_length += euclidean_distance_3d_numpy(curve_points[coord_index-1], coord_copy)
            coord_copy[axis_index] = coord_copy[axis_index] + offset_direction * curve_point_to_mid(curr_curve_length, radius=11, length=250)
            adjusted_curve.append(coord_copy)
          curve_points = np.array(adjusted_curve)
          
          fitted_curves.append(curve_points)
          
          cam_count += 1
        
        unique_pairs = list(combinations(fitted_curves, 2))

        for pair in unique_pairs:
          curve_1 = pair[0]
          curve_2 = pair[1]
          
          L1 = get_curve_length(curve_1)
          L2 = get_curve_length(curve_2)
          
          length_lim = min(L1, L2)
          print(f"L1: {L1}\nL2: {L2}\nlength_lim: {length_lim}")
          
          resample_1, _ = tentacle_fit.resampleCurvePoints(curve_1, point_dist_lim=100, length_lim=length_lim)
          resample_2, _ = tentacle_fit.resampleCurvePoints(curve_2, point_dist_lim=100, length_lim=length_lim)
          
          L1 = get_curve_length(resample_1)
          L2 = get_curve_length(resample_2)
          print("AFTER")
          print(f"L1: {L1}\nL2: {L2}")
          
          squared_errors = np.sum((resample_1 - resample_2) ** 2, axis=1)
          rmse = np.sqrt(np.mean(squared_errors))
          
          count = 0
          curve_meshs_array = []
          for curve_points in [resample_1, resample_2]:
            color = [0, 0, 0]
            color[count] = 1
            curve_color = o3d.utility.Vector3dVector([color for _ in range(len(curve_points))])
            curve_meshs = draw_spheres(curve_points, curve_color, show=False, radius=1)
            
            curve_meshs_array += curve_meshs
            
            count += 1
          
          print(f"Error: {rmse}")
          axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
          all_items = [pcd, axis] + curve_meshs_array
          o3d.visualization.draw_geometries(all_items)

    case 14:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)
      
      
      RMSE_RES_PATH = "/home/anyone/Documents/masters/tenticle/rmse_res_with_servo_4.json"
      
      saved_rmse_res = []
      if os.path.exists(RMSE_RES_PATH):
        with open(RMSE_RES_PATH, "r") as f:
          try:
            saved_rmse_res = json.load(f)
            print(f"saved: {saved_rmse_res}")
            # Ensure we’re working with a list
            if not isinstance(saved_rmse_res, list):
              saved_rmse_res = []
          except json.JSONDecodeError:
            # File is empty or invalid
            saved_rmse_res = []
      else:
        file_path = Path(RMSE_RES_PATH)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        saved_rmse_res = []

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()
      
      visualizer = Open3DVisualizer()
      
      num_iteration = 200
      for iteration in range(num_iteration):
        print(f"\n=== Iteration {iteration + 1}/{num_iteration} ===")
        
        gripper.home()
        time.sleep(0.05)
        rand_gripper_poses, rand_servo_amount = GetRandTentaclePoses(gripper, max_offset=800)
        print(f"rand_servo_amount: {rand_servo_amount}")
        gripper.move(rand_gripper_poses)
        time.sleep(0.05)

        all_frames = tentacle_fit.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks()
        
        xyz, rgb = tentacle_fit.get_segment_xyzrgb()
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(use_longest_path=True)
        all_medial_curves = tentacle_fit.fitMedialAxisToCurve()
        
        offset_aligned = {}
        for serial, curve_data in all_medial_curves.items():
          curve_points, coeffs = curve_data
          
          # offset spline to center of tentacle
          axis_index, offset_direction = MIDPOINT_OFFSET[serial]
          curr_curve_length = 0
          adjusted_curve = []
          for coord_index, coord in enumerate(curve_points):
            coord_copy = copy.deepcopy(coord)
            if coord_index > 0:
              curr_curve_length += euclidean_distance_3d_numpy(curve_points[coord_index-1], coord_copy)
            coord_copy[axis_index] = coord_copy[axis_index] + offset_direction * curve_point_to_mid(curr_curve_length, radius=10.5, length=250)
            # coord_copy[axis_index] = coord_copy[axis_index] + offset_direction * 15
            adjusted_curve.append(coord_copy)
          curve_points = np.array(adjusted_curve)
          
          offset_aligned[serial] = (curve_points, coeffs)
          
        all_rmse_data = tentacle_fit.compareFittedCurves(offset_aligned)
        for rmse_data in all_rmse_data.values():
          rmse, [resampled_1, resampled_2], length_lim = rmse_data
          count = 0
          curve_meshs_array = []
          for curve_points in [resampled_1, resampled_2]:
            color = [0, 0, 0]
            color[count] = 1
            curve_color = o3d.utility.Vector3dVector([color for _ in range(len(curve_points))])
            curve_meshs = draw_spheres(curve_points, curve_color, show=False, radius=1)
            
            curve_meshs_array += curve_meshs
            
            count += 1
          
          # axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
          # all_items = [pcd, axis] + curve_meshs_array
          # o3d.visualization.draw_geometries(all_items)
          
          # # Queue visualization (non-blocking)
          # visualizer.show([], curve_meshs_array, pcd)
          # # Small delay between iterations
          # time.sleep(0.5)

          saved_rmse_res.append({
            "rmse": rmse,
            "servo_pull": rand_servo_amount,
            "length_lim": length_lim,
          })

        try:
          with open(RMSE_RES_PATH, "w") as json_file:
            json.dump(saved_rmse_res, json_file, indent=2) # 'indent' for pretty-printing
            print("Data successfully written to output.json")
        except IOError as e:
          print(f"Error writing to file: {e}")
          
      # visualizer.stop()
    
    case 15:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      tentacle_fit = TF(
        "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"
      )
      tentacle_fit.initialize()
      
      num_iteration = 100
      while True:
        gripper.home()
        time.sleep(0.05)
        rand_gripper_poses, rand_servo_amount = GetRandTentaclePoses(gripper, max_offset=800)
        print(f"rand servo pose: {rand_gripper_poses}")
        print(f"rand_servo_amount: {rand_servo_amount}")
        
        max_vals = gripper.max_values
        max_vals[0] = gripper.min_values[0]
        # max_vals[2] = gripper.min_values[2]
        
        print("min vals", max_vals)
        gripper.move(max_vals)
        time.sleep(0.05)

        all_frames = tentacle_fit.get_frames()

        masks_data = tentacle_fit.get_tentacle_masks()
        
        xyz, rgb = tentacle_fit.get_segment_xyzrgb()
        xyz = np.vstack(xyz)
        rgb = np.vstack(rgb)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb)
        voxel_size = 0.5
        pcd = pcd.voxel_down_sample(voxel_size)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

        all_medial_xyz, medial_xyz_obj = tentacle_fit.getTentacleMedialXYZ(use_longest_path=True)
        
        cumulative_shifted_medial_xyz = []
        no_groove_all_medial_xyz = []
        
        count = 0
        
        for serial, medial_xyz in medial_xyz_obj.items():
          # if count != 0: continue
          medial_xyz = removeGrooves(serial, medial_xyz)
          no_groove_all_medial_xyz.append(removeGrooves)
          
          axis_index, offset_direction = MIDPOINT_OFFSET[serial]
          print(axis_index, offset_direction)
          medial_xyz[:, axis_index] += offset_direction * 12
          print(serial, medial_xyz.shape)
          cumulative_shifted_medial_xyz.append(medial_xyz)
          count += 1
        # print(len(cumulative_shifted_medial_xyz))
        # avg_cumulative_shifted_medial_xyz = average_curves(cumulative_shifted_medial_xyz)
        cumulative_shifted_medial_xyz = np.concatenate(cumulative_shifted_medial_xyz, axis=0)
        print(cumulative_shifted_medial_xyz.shape)
        
        sorted_indices = np.argsort(cumulative_shifted_medial_xyz[:, 2])
        ordered_all_medial_xyz = cumulative_shifted_medial_xyz[sorted_indices]
        for xyz in ordered_all_medial_xyz:
          print(xyz)
        # ordered_all_medial_xyz = tentacle_fit.order_points_by_distance(cumulative_shifted_medial_xyz)
        print(ordered_all_medial_xyz.shape)
        ordered_all_medial_xyz = ordered_all_medial_xyz[::10]
        
        fitted_curve_points, _ = tentacle_fit.fitPointsToCurve(ordered_all_medial_xyz, num_coeffs=4, num_samples=200)
        
        # # longest medial path
        N = len(ordered_all_medial_xyz)
        colors = [
          [i / (N - 1),        # R goes 0 → 1
          0,                 
          1 - i / (N - 1)]    # B goes 1 → 0
          for i in range(N)
        ]
        medial_rgb = o3d.utility.Vector3dVector(colors)
        all_medial_meshs = draw_spheres(ordered_all_medial_xyz, medial_rgb, show=False, radius=1)
        
        # # longest medial path
        N = len(fitted_curve_points)
        colors = [
          [i / (N - 1),        # R goes 0 → 1
          0,                 
          1 - i / (N - 1)]    # B goes 1 → 0
          for i in range(N)
        ]
        medial_rgb = o3d.utility.Vector3dVector(colors)
        curve_meshs = draw_spheres(fitted_curve_points, medial_rgb, show=False, radius=1.5)
        
        
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
        all_items = [axis, pcd] + all_medial_meshs + curve_meshs
        o3d.visualization.draw_geometries(all_items)
    
    case 16:
      gripper = Gripper(gripper_config)
      TIME_BASED_DRIVE = 4
      SetDriveMode(gripper, TIME_BASED_DRIVE)
      setDriveTime(gripper, 1500)

      num_iteration = 200
      gripper.home()
      time.sleep(0.05)
      rand_gripper_poses, rand_servo_amount = GetRandTentaclePoses(gripper, max_offset=800)
      print(f"rand servo pose: {rand_gripper_poses}")
      print(f"rand_servo_amount: {rand_servo_amount}")
      
      max_vals = gripper.max_values
      max_vals[2] = gripper.min_values[2]
      # max_vals[2] = gripper.min_values[2]
      
      print("min vals", max_vals)
      gripper.move(max_vals)
      time.sleep(0.05)
    
    case 17:
      def fit_plane(points):
        points = np.asarray(points)
        A = np.column_stack((points[:, 0], points[:, 1], np.ones(len(points))))
        B = -points[:, 2]
        coeffs, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
        a, b, c = coeffs
        return np.array([a, b, 1.0, c])

      def point_to_plane_distance(plane, points):
        A, B, C, D = plane
        points = np.asarray(points)

        num = np.abs(A*points[:,0] + B*points[:,1] + C*points[:,2] + D)
        denom = np.sqrt(A*A + B*B + C*C)

        return num / denom  # mm if inputs are mm

      # Example: synthetic points on a plane with noise
      np.random.seed(0)
      points = np.array([[x, y, 1000 + np.random.normal(0, 2)]
        for x in range(10)
        for y in range(10)]
      )

      plane = fit_plane(points)
      errors = point_to_plane_distance(plane, points)

      print("Mean error (mm):", np.mean(errors))
      print("RMSE (mm):", np.sqrt(np.mean(errors**2)))
      print("Max error (mm):", np.max(errors))

      
if __name__ == "__main__":
  config = pydantic.parse_file_as(
    path="/home/anyone/Documents/masters/tenticle/tentacle_configs/gripper_config.json",
    type_=GripperConfig,
  )
  logging.info(f"Config: {config}")
  main(config)
