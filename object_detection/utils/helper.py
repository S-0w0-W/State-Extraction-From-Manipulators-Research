import copy
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
import open3d as o3d

def Filter3DOutlier(array, z_score_threshold = 2.5):
  arr_copy = array
  if not isinstance(arr_copy, np.ndarray):
    print('NOT NP')
    arr_copy = np.array(array)

  target_cols = [2]

  # calculate z-score
  std_dev = np.std(arr_copy)
  mean = np.mean(arr_copy)

  z_scores = (arr_copy[:, target_cols] - mean) / std_dev
  z_score_mask = np.all(np.abs(z_scores) < z_score_threshold, axis=1)
  filtered_arr = arr_copy[z_score_mask]

  return filtered_arr

def FilterDistance(array, upper_bound = [300, 420, -30], lower_bound = [0, 0, -300]):
  arr_copy = array
  if not isinstance(arr_copy, np.ndarray):
    print('NOT NP')
    arr_copy = np.array(array)

  target_cols = [0, 1, 2]

  world_coords = arr_copy[:, target_cols]
  in_range_mask = np.all((world_coords >= lower_bound) & (world_coords <= upper_bound), axis=1)
  filtered_arr = arr_copy[in_range_mask]
  return filtered_arr

def line_intersection(line1, line2):
  xdiff = (line1[0][0] - line1[1][0], line2[0][0] - line2[1][0])
  ydiff = (line1[0][1] - line1[1][1], line2[0][1] - line2[1][1])

  def det(a, b):
      return a[0] * b[1] - a[1] * b[0]

  div = det(xdiff, ydiff)
  if div == 0:
      raise Exception('lines do not intersect')

  d = (det(*line1), det(*line2))
  x = det(d, xdiff) / div
  y = det(d, ydiff) / div
  return int(x), int(y)

def average_rvecs(rvec_list):
  """
  Averages a list of rvecs (rotation vectors from cv2) by converting to
  rotation matrices, averaging them, and converting back.

  Args:
      rvec_list (List[np.ndarray]): List of (3, 1) or (1, 3) rotation vectors.

  Returns:
      np.ndarray: Averaged rotation vector of shape (3, 1)
  """
  if len(rvec_list) == 0:
    raise ValueError("Empty rvec list")

  # Convert to rotation matrices
  rot_matrices = []
  for rvec in rvec_list:
    rvec = np.asarray(rvec).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    rot_matrices.append(R)

  # Average rotation matrices
  R_avg = np.mean(rot_matrices, axis=0)

  # Re-orthonormalize the result using SVD
  U, _, Vt = np.linalg.svd(R_avg)
  R_avg_orthonormal = U @ Vt

  # Convert back to rvec
  rvec_avg, _ = cv2.Rodrigues(R_avg_orthonormal)
  return rvec_avg

def has_overlap(mask, x, y, radius):
  """
  mask   : 2D numpy array (uint8 or bool)
  x, y   : pixel coordinate (col, row)
  radius : half-width of square region
  """
  h, w = mask.shape

  # Clip region so it stays inside image
  x1 = max(x - radius, 0)
  x2 = min(x + radius, w - 1)
  y1 = max(y - radius, 0)
  y2 = min(y + radius, h - 1)

  region = mask[y1:y2+1, x1:x2+1]
  return np.any(region)   # True if any overlap

# def relative_transform(base, align_to_base_list):
#   """
#   Returns the 4x4 transform of object A relative to object B.
#   """
#   aligned_list = []
#   for not_aligned in align_to_base_list:
#     not_aligned_inv = np.linalg.inv(not_aligned)
#     aligned_list.append(not_aligned_inv @ base)

#   return aligned_list

def relative_transform(base, world_transform_list):
    """
    Given a base 4x4 transform (in world frame) and a list of other 4x4
    transforms (in world frame), return their transforms relative to base.
    """
    print(base)
    base_inv = np.linalg.inv(base)
    aligned = [base_inv @ T for T in world_transform_list]
    return aligned

import numpy as np

def euclidean_distance_between_objects(base_T, other_Ts):
  """
  Compute Euclidean distances from multiple objects to a base object.
  Works even if inputs are Python lists.
  """
  base_T = np.array(base_T["trans"])
  base_pos = base_T[:3, 3]

  distances = []
  for T in other_Ts:
    pos = T["trans"][:3, 3]
    dist = np.linalg.norm(pos - base_pos)
    distances.append({
      "name": T['part_name'],
      "euc_dist": dist,
    })

  return distances

def euclidean_distance_between_3d_points(base_T, other_Ts):
  base_T = np.array(base_T)

  distances = []
  for T in other_Ts:
    T = np.array(T)
    dist = np.linalg.norm(base_T - T)
    distances.append(dist)

  return distances

def revert_rotation_then_get_translation(T):
  R = T[:3, :3]
  t = T[:3, 3]
  t_no_rot = R.T @ t  # apply inverse rotation
  return t_no_rot

def offset_point_from_transform(T, axis, distance):
  origin = T[:3, 3]
  axis_index = {'x': 0, 'y': 1, 'z': 2}[axis.lower()]
  direction = T[:3, axis_index]
  direction /= np.linalg.norm(direction)
  return origin - distance * direction

def offset_transform_along_axis(T, axis, distance):
    """
    Returns a new 4x4 transform with the translation offset along
    one of the local axes ('x', 'y', or 'z') by the given distance.
    """
    T = np.array(T, dtype=float)
    new_T = T.copy()

    # Extract axis direction in world coordinates
    axis_index = {'x': 0, 'y': 1, 'z': 2}[axis.lower()]
    direction = T[:3, axis_index]
    direction /= np.linalg.norm(direction)

    # Apply offset to translation
    new_T[:3, 3] = T[:3, 3] + distance * direction

    return new_T