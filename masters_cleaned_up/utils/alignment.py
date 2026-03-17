import numpy as np
import cv2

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

def FilterDistance(array, upper_bound = [300, 420, -30], lower_bound = (0, 0, -300)):
  arr_copy = array
  if not isinstance(arr_copy, np.ndarray):
    print('NOT NP')
    arr_copy = np.array(array)

  target_cols = [0, 1, 2]

  world_coords = arr_copy[:, target_cols]
  in_range_mask = np.all((world_coords >= lower_bound) & (world_coords <= upper_bound), axis=1)
  filtered_arr = arr_copy[in_range_mask]
  return filtered_arr