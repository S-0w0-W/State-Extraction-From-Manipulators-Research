from cares_lib.vision.STagDetector import STagDetector
from cares_lib.vision.Camera import Camera
from realsense_camera_d400s.charuco_calibration import CharucoCalibrate as cc
from realsense_camera_d400s.camera_data import RealSenseCameraData as RS
import cv2
import json
import numpy as np
import stag
from PIL import Image
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import random
import stag
import open3d as o3d
import time


CAMERA_MATRIX_PATH = "/home/anyone/Documents/masters/camera_matrix.txt"
DIST_COEFF_MATRIX_PATH = "/home/anyone/Documents/masters/camera_dist_coeff.txt"

def get_random_rgb_color(normalise = False):
  """Generates a random RGB color as a tuple (R, G, B)."""
  red = random.randint(0, 255)
  green = random.randint(0, 255)
  blue = random.randint(0, 255)

  if normalise:
    return (red/255, green/255, blue/255)
  return (red, green, blue)


def pixel_to_cam(x, y, depth, camera_matrix):
  pixelCoordMatrix = np.array([x, y, 1])
  
  invCamMatrix = np.linalg.inv(camera_matrix)

  camCoord = depth * invCamMatrix @ pixelCoordMatrix

  return camCoord

def cam_to_world(camCoord, rotMatrix, transMatrix):
  # Ensure input camCoord is a (3, 1) column vector
  camCoord = np.asarray(camCoord).reshape(3, 1)
  
  # Convert rvec to rotation matrix
  rotMatrix, _ = cv2.Rodrigues(rotMatrix)

  # Ensure tvec is also a column vector
  tvec = np.asarray(transMatrix).reshape(3, 1)

  # Inverse transform: X_world = R.T @ (X_cam - t)
  worldCoord = rotMatrix.T @ (camCoord - tvec)

  return worldCoord.ravel()  # shape = (3,)

# Inverse transform: X_world = R.T @ (X_cam - t)
def cam_to_charuco_world(point_cam, R, t):
  R_charuco, _ = cv2.Rodrigues(R)
  t_charuco = t.reshape(3, 1)
  point_cam = np.asarray(point_cam).reshape(3, 1)
  return (R_charuco.T @ (point_cam - t_charuco)).flatten()

def pixel_to_world(x, y, depth, camera_matrix, rotMatrix, transMatrix):
  return cam_to_world(
    pixel_to_cam(x, y, depth, camera_matrix),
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
  return int(x), int(y)



def main():
  # saved_calibration_data = None
  # with open("/home/anyone/Documents/masters/calibration_data_factory.json") as f:
  #   saved_calibration_data = json.load(f)
  # camera_matrix = np.array(saved_calibration_data['color']["camera_matrix"])
  # distortion_coeff = np.array(saved_calibration_data['color']["dist_coeffs"])

  # CC = cc(ARUCO_DICT=cv2.aruco.DICT_4X4_50, SQUARE_LENGTH=65, MARKER_LENGTH=48, SQUARES_VERTICALLY=6, SQUARES_HORIZONTALLY=4)
  CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)
  # cv2.imwrite("/home/anyone/Documents/masters/object_detection/utils/charuco_board.png", CC.get_board())
  # CC.show_board()
  
  stageDetector = STagDetector(40, 11)
  # print(stageDetector.get_marker_poses)

  rs = RS()
  rs.start_all_pipelines()

  # Define text properties
  fontFace = cv2.FONT_HERSHEY_SIMPLEX
  fontScale = 0.6
  thickness = 2
  lineType = cv2.LINE_AA

  detected_color = (0, 0, 225)
  window_size = 21

  # calc rvec tvec for devices
  rvec_arr = {}
  tvec_arr = {}
  tvec_arr = {}
  device_transforms = {}
  frames = rs.get_frames()
  for serial, frame_obj in frames.items():
    color_image = frame_obj["color_image"]
    depth_image = frame_obj["depth_image"]

    marker_corners, marker_ids, charuco_corners, charuco_corner_ids,  marked_img = CC.getCornersAndIds(color_image)

    camera_matrix = rs.devices[serial][rs.CAMERA_MATRIX_KEY]
    distortion_coeff = rs.devices[serial][rs.DISTORTION_COEFFS_KEY]
    print(f"cam {serial}: camera_matrix: {camera_matrix}")
    print(f"cam {serial}: distortion_coeff: {distortion_coeff}")
    rvec = np.empty(1)
    tvec = np.empty(1)
    _, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(charuco_corners, charuco_corner_ids, CC.BOARD, camera_matrix, distortion_coeff, rvec, tvec)
    print(f"cam {serial}: rvec: {rvec}")
    print(f"cam {serial}: tvec: {tvec}")
    rvec_arr[serial] = rvec
    tvec_arr[serial] = tvec
  print(f"rvec: {len(rvec_arr)}")
  print(f"tvec: {len(tvec_arr)}")  

  # # create visualizer and window.
  # vis = o3d.visualization.Visualizer()
  # vis.create_window(height=960, width=1080)

  # # initialize pointcloud instance.
  # pcd = o3d.geometry.PointCloud()

  # # include it in the visualizer before non-blocking visualization.
  # vis.add_geometry(pcd)

  # # to add new points each dt secs.
  # dt = 0.01
  # # number of points that will be added
  # n_new = 10

  # previous_t = time.time()

  while True:
    frames = rs.get_frames()

    printed_str = ""

    xyz_points = []
    point_colors = []

    for serial, frame_obj in frames.items():
      camera_matrix = rs.devices[serial][rs.CAMERA_MATRIX_KEY]
      distortion_coeff = rs.devices[serial][rs.DISTORTION_COEFFS_KEY]

      color_image = frame_obj["color_image"]
      depth_image = frame_obj["depth_image"]

      marker_corners, marker_ids, charuco_corners, charuco_corner_ids,  marked_img = CC.getCornersAndIds(color_image)

      # rvec = np.empty(1)
      # tvec = np.empty(1)
      # _, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(charuco_corners, charuco_corner_ids, CC.BOARD, camera_matrix, distortion_coeff, rvec, tvec)
      
      cv2.drawFrameAxes(marked_img, camera_matrix, distortion_coeff, rvec_arr[serial], tvec_arr[serial], 20)

      corners, ids = stageDetector.test(color_image)

      cam_depth_window_avg = 0
      for j in range(len(corners)):
        coord = line_intersection((corners[j][0][0], corners[j][0][2]), (corners[j][0][1], corners[j][0][3]))
        color_image = cv2.circle(marked_img, tuple(coord), 5, detected_color, 2)
        # cv2.putText(marked_img, f"ID{ids[j]} Detected", tuple(coord), fontFace, fontScale, detected_color, thickness, lineType)

        
        if ids[j] == 2:
          depth = depth_image[coord[1], coord[0]]

          corners_int = np.round(corners[j]).astype(np.int32)
          mask = np.zeros_like(depth_image, dtype=np.uint8)
          cv2.fillConvexPoly(mask, corners_int, 1)
          masked_values = depth_image[mask == 1]
          depth = np.median(masked_values)

          # flip coords
          stag_world_custom = pixel_to_world(coord[0], coord[1], depth, camera_matrix, rvec_arr[serial], tvec_arr[serial])
          xyz_points.append(stag_world_custom)
          point_colors.append(np.asarray(get_random_rgb_color(normalise=True)))

          cv2.circle(marked_img, tuple(coord), 5, detected_color, 2)
          cv2.putText(marked_img, f"ID{ids[j]}: {stag_world_custom}", tuple(coord), fontFace, fontScale, detected_color, thickness, lineType)

          dx, dy, dz = stag_world_custom
          printed_str += f"cam[{serial}]: {dx, dy, dz,} | "

      cv2.imshow(f"cam {serial}", marked_img)
      
    print(printed_str, end='\r', flush=True)
    grid_res = 50
    x_vals = np.linspace(0, CC.SQUARES_VERTICALLY * CC.SQUARE_LENGTH, grid_res)
    y_vals = np.linspace(0, CC.SQUARES_HORIZONTALLY * CC.SQUARE_LENGTH, grid_res)

    for y in y_vals:
      for x in x_vals:
        xyz_points.append([x, y, 0.0])  # Z = 0 means on the board plane
        if x == 0 and y == 0:
          point_colors.append([0, 1, 0])  # green corner
        else:
          point_colors.append([1, 0, 0])  # red

    # pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(np.vstack(xyz_points))
    # pcd.colors = o3d.utility.Vector3dVector(np.vstack(point_colors))
    # axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1)
    # o3d.visualization.draw_geometries([pcd])

    if cv2.waitKey(1) & 0xFF == ord('q'):
      rs.stop_all_pipelines()
      cv2.destroyAllWindows()
      # vis.destroy_window()
      break

if __name__ == '__main__':
  main()