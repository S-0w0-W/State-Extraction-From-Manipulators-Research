import numpy as np
import cv2
import os

class CharucoCalibrate:
  def __init__(
    self,
    ARUCO_DICT = cv2.aruco.DICT_6X6_250,
    SQUARES_VERTICALLY = 7,
    SQUARES_HORIZONTALLY = 5,
    SQUARE_LENGTH = 0.03,
    MARKER_LENGTH = 0.015,
    LENGTH_PX = 1500,
    MARGIN_PX = 20,
    SAVE_NAME = 'ChArUco_Marker.png',
    CHARUCO_PARAMS = cv2.aruco.DetectorParameters()
  ):
    self.ARUCO_DICT = ARUCO_DICT
    self.SQUARES_VERTICALLY = SQUARES_VERTICALLY
    self.SQUARES_HORIZONTALLY = SQUARES_HORIZONTALLY
    self.SQUARE_LENGTH = SQUARE_LENGTH
    self.MARKER_LENGTH = MARKER_LENGTH
    self.LENGTH_PX = LENGTH_PX
    self.MARGIN_PX = MARGIN_PX
    self.SAVE_NAME = SAVE_NAME
    self.CHARUCO_PARAMS = CHARUCO_PARAMS

    self.board = cv2.aruco.CharucoBoard(
      (SQUARES_VERTICALLY, SQUARES_HORIZONTALLY),
      SQUARE_LENGTH,
      MARKER_LENGTH,
      cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    )
    self.charuco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    self.imageShape = {}

  def show_board(self):
    size_ratio = self.SQUARES_HORIZONTALLY / self.SQUARES_VERTICALLY
    board_img = cv2.aruco.CharucoBoard.generateImage(self.board, (self.LENGTH_PX, int(self.LENGTH_PX*size_ratio)), marginSize=self.MARGIN_PX)
    cv2.imshow("Charuco_board", board_img)
  
  def getCornersAndIds(self, type, image, save_loc, save_name):
    img_copy = image.copy()

    # Ensure image is RGB
    if len(img_copy.shape) < 3:
      img_copy = cv2.cvtColor(img_copy, cv2.COLOR_GRAY2RGB)

    # Convert to grayscale for Charuco processing
    gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)

    # Detect markers
    marker_corners, marker_ids, rejected_corners = cv2.aruco.detectMarkers(
      img_copy, self.charuco_dict, parameters=self.CHARUCO_PARAMS
    )
    cv2.aruco.refineDetectedMarkers(
      img_copy, self.board, marker_corners, marker_ids, rejected_corners
    )

    self.imageShape.setdefault(type, img_copy.shape)

    if len(marker_corners) > 0:
      _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners, marker_ids, gray, self.board
      )

      # Check if charuco_corners is valid before drawing
      if charuco_corners is not None and charuco_ids is not None and len(charuco_corners) > 0:
        cv2.aruco.drawDetectedCornersCharuco(img_copy, charuco_corners, charuco_ids)

      cv2.aruco.drawDetectedMarkers(img_copy, marker_corners, marker_ids)

      marked_loc = save_loc + '/marked' if save_loc else None
      if marked_loc:
        if not os.path.isdir(marked_loc): os.makedirs(marked_loc)
        cv2.imwrite(os.path.join(marked_loc, save_name + '.jpg'), img_copy)

      return charuco_corners, charuco_ids, img_copy
    return [], [], []

  def calibrate_list(self, images: list):
    all_corners, all_ids = []
    for image in images:
      curr_corners, curr_ids =  self.getCornersAndIds(image)
      all_corners.append(curr_corners)
      all_ids.append(curr_ids)

      ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        all_corners,
        all_ids,
        self.board,
        image.shape,
        camera_matrix,
        dist_coeffs
      )
  
  def get_calibration(self, type, all_corners, all_corner_ids, image = None, save_loc = None):
    camera_matrix = np.eye(3, dtype=np.float32)  # Identity matrix (3x3)
    dist_coeffs = np.zeros((5, 1), dtype=np.float32)  # Distortion coefficients (5x1)
    (ret, camera_matrix, dist_coeffs, rvecs, tvecs) = cv2.aruco.calibrateCameraCharuco(
      all_corners,
      all_corner_ids,
      self.board,
      self.imageShape[type][:2],
      camera_matrix,
      dist_coeffs
    )
    total_error = 0
    total_points = 0
    all_obj_points = self.board.getChessboardCorners()
    for i in range(len(all_corners)):  # Loop through all images
      # Project 3D object points to 2D image plane
      relevent_points = np.array([all_obj_points[id] for id in all_corner_ids[i]], dtype=np.float32)
      projected_points, _ = cv2.projectPoints(relevent_points, rvecs[i], tvecs[i], camera_matrix, dist_coeffs)

      # Check if charuco_corners is valid before drawing
      if projected_points is not None and all_corner_ids[i] is not None and len(projected_points) > 0 and image is not None and save_loc is not None:
        projected_corners_image = image.copy()
        cv2.aruco.drawDetectedCornersCharuco(projected_corners_image, projected_points, all_corner_ids[i], (0, 0, 255))

        projected_img_loc = save_loc + "/projected"
        if not os.path.isdir(projected_img_loc): os.makedirs(projected_img_loc)
        cv2.imwrite(os.path.join(projected_img_loc, str(i) + '.jpg'), projected_corners_image)

      # Compute the per-point error (Euclidean distance)
      error = cv2.norm(all_corners[i], projected_points, cv2.NORM_L2) / len(projected_points)
      total_error += error
      total_points += 1

    # Compute the final mean reprojection error
    mean_error = total_error / total_points

    return ret, camera_matrix, dist_coeffs, rvecs, tvecs, mean_error

  def stereoCalibrate(self, corners_left, calibration_left, corners_right, calibration_right):
    # print(len(self.board.getChessboardCorners()), len(corners_left), len(corners_right))
    # print(calibration_left, calibration_right)
    retval, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
      self.board.getChessboardCorners(), corners_left, corners_right,
      calibration_left['camera_matrix'], calibration_left['dist_coeffs'], calibration_right['camera_matrix'], calibration_right['dist_coeffs'], self.imageShape[type][:2],
      criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5),
      flags=cv2.CALIB_FIX_INTRINSIC
    )
    return {
      "retval": retval,
      "K1": K1,
      "D1": D1,
      "K2": K2,
      "D2": D2,
      "R": R,
      "T": T,
      "E": E,
      "F": F
    }
  
  def getReprojectionError(self, corners, camera_matrix, distortion_coeff, image, ):
    # retval, rvecs, tvecs = cv2.solvePnP(self.)

    rvecs, tvecs, _objPoints = cv2.aruco.estimatePoseSingleMarkers(corners, self.MARKER_LENGTH, camera_matrix, distortion_coeff)
    projected_points, _ = cv2.projectPoints(_objPoints, rvecs, tvecs, camera_matrix, distortion_coeff)

    # Check if charuco_corners is valid before drawing
    if projected_points is not None and all_corner_ids[i] is not None and len(projected_points) > 0 and image is not None and save_loc is not None:
      projected_corners_image = image.copy()
      cv2.aruco.drawDetectedCornersCharuco(projected_corners_image, projected_points, all_corner_ids[i], (0, 0, 255))

      projected_img_loc = save_loc + "/projected"
      if not os.path.isdir(projected_img_loc): os.makedirs(projected_img_loc)
      cv2.imwrite(os.path.join(projected_img_loc, str(i) + '.jpg'), projected_corners_image)

    # Compute the per-point error (Euclidean distance)
    error = cv2.norm(all_corners[i], projected_points, cv2.NORM_L2) / len(projected_points)
    total_error += error
    total_points += 1

    # Compute the final mean reprojection error
    mean_error = total_error / total_points
    