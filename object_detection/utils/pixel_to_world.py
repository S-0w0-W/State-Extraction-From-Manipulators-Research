import cv2
import numpy as np

def pixel_to_cam(pixel_coords, depths, camera_matrix):
  pixel_coords = np.asarray(pixel_coords)
  depths = np.asarray(depths)

  ones = np.ones((pixel_coords.shape[0], 1))
  pixel_coords_hom = np.hstack((pixel_coords, ones)).T
  
  invCamMatrix = np.linalg.inv(camera_matrix)

  camCoord = (invCamMatrix @ pixel_coords_hom) * depths

  return camCoord

def cam_to_world(camCoord, rotMatrix, transMatrix):
  camCoord = np.asarray(camCoord)
  
  # Convert rvec to rotation matrix
  rotMatrix, _ = cv2.Rodrigues(rotMatrix)
  R_inv = rotMatrix.T

  # Ensure tvec is also a column vector
  tvec = np.asarray(transMatrix).reshape(3, 1)

  print(f"R_inv: {R_inv.shape}")
  print(f"camCoord: {camCoord.T.shape}")
  print(f"tvec: {tvec.shape}")

  # Inverse transform: X_world = R.T @ (X_cam - t)
  worldCoord = R_inv @ (camCoord - tvec)

  return worldCoord.T  # shape = (n, 3)

def pixel_to_world(pixel_coords, depth, camera_matrix, rotMatrix, transMatrix):
  return cam_to_world(
    pixel_to_cam(pixel_coords, depth, camera_matrix),
    rotMatrix,
    transMatrix
  )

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
  return x, y