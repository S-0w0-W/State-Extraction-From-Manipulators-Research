import numpy as np
import cv2
import os

class CharucoCalibrate:
  def __init__(
    self,
    ARUCO_DICT = cv2.aruco.DICT_6X6_250,
    SQUARES_VERTICALLY = 7,
    SQUARES_HORIZONTALLY = 5,
    SQUARE_LENGTH = 49,
    MARKER_LENGTH = 19,
    LENGTH_PX = 1500,
    MARGIN_PX = 20,
    SAVE_NAME = 'charuco_marker.png',
    CHARUCO_PARAMS = cv2.aruco.DetectorParameters_create()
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
    self.ARUCO_DICT_OBJECT = cv2.aruco.Dictionary_get(ARUCO_DICT)
    self.BOARD = cv2.aruco.CharucoBoard_create(
      SQUARES_VERTICALLY, SQUARES_HORIZONTALLY,
      SQUARE_LENGTH,
      MARKER_LENGTH,
      self.ARUCO_DICT_OBJECT
    )

    self.imageShape = {}

  def show_board(self):
    size_ratio = self.SQUARES_HORIZONTALLY / self.SQUARES_VERTICALLY
    # board_img = cv2.aruco.CharucoBoard.generateImage(self.board, (self.LENGTH_PX, int(self.LENGTH_PX*size_ratio)), marginSize=self.MARGIN_PX)
    board_img = self.BOARD.draw((self.LENGTH_PX, int(self.LENGTH_PX*size_ratio)), marginSize=self.MARGIN_PX)

    print("Measure marker and square now and press any key for next step")
    cv2.imshow("Charuco Board", board_img)
    cv2.waitKey(0)
  def get_board(self):
    size_ratio = self.SQUARES_HORIZONTALLY / self.SQUARES_VERTICALLY
    # board_img = cv2.aruco.CharucoBoard.generateImage(self.board, (self.LENGTH_PX, int(self.LENGTH_PX*size_ratio)), marginSize=self.MARGIN_PX)
    board_img = self.BOARD.draw((self.LENGTH_PX, int(self.LENGTH_PX*size_ratio)), marginSize=self.MARGIN_PX)
    return board_img

  def getCornersAndIds(self, image):
    img_copy = image.copy()

    # Ensure image is RGB
    if len(img_copy.shape) < 3:
      img_copy = cv2.cvtColor(img_copy, cv2.COLOR_GRAY2RGB)

    # Convert to grayscale for Charuco processing
    gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)

    self.CHARUCO_PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    self.CHARUCO_PARAMS.cornerRefinementWinSize = 5  # try 3–7
    self.CHARUCO_PARAMS.cornerRefinementMinAccuracy = 0.01  # lower is more accurate but slower
    self.CHARUCO_PARAMS.cornerRefinementMaxIterations = 50

    # Detect markers
    marker_corners, marker_ids, rejected_corners = cv2.aruco.detectMarkers(
      img_copy, self.ARUCO_DICT_OBJECT, parameters=self.CHARUCO_PARAMS
    )
    cv2.aruco.refineDetectedMarkers(
      img_copy, self.BOARD, marker_corners, marker_ids, rejected_corners
    )

    if len(marker_corners) > 0:
      _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners, marker_ids, gray, self.BOARD
      )

      # Check if charuco_corners is valid before drawing
      if charuco_corners is not None and charuco_ids is not None and len(charuco_corners) > 0:
        cv2.aruco.drawDetectedCornersCharuco(img_copy, charuco_corners, charuco_ids)

      cv2.aruco.drawDetectedMarkers(img_copy, marker_corners, marker_ids)
      return marker_corners, marker_ids, charuco_corners, charuco_ids, img_copy

    return [], [], [], [], img_copy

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
  
  def get_calibration(self, type, all_corners, all_corner_ids):
    camera_matrix = np.eye(3, dtype=np.float32)  # Identity matrix (3x3)
    dist_coeffs = np.zeros((5, 1), dtype=np.float32)  # Distortion coefficients (5x1)
    (ret, camera_matrix, dist_coeffs, rvecs, tvecs, stdDeviationsIntrinsics, stdDeviationsExtrinsics, _) = cv2.aruco.calibrateCameraCharucoExtended(
      all_corners,
      all_corner_ids,
      self.board,
      self.imageShape[type][:2],
      camera_matrix,
      dist_coeffs
    )
    return ret, camera_matrix, dist_coeffs, rvecs, tvecs, stdDeviationsIntrinsics, stdDeviationsExtrinsics

  def stereoCalibrate(self, relevant_obj_corners, corners_left, calibration_left, corners_right, calibration_right):
    rot_matrix = np.zeros((3, 3), dtype=np.float32)
    trans_matrix = np.zeros((1, 3), dtype=np.float32)

    _, _, _, _, _, rot_matrix, trans_matrix, _, _ = cv2.stereoCalibrate(
      relevant_obj_corners, corners_left, corners_right,
      calibration_left['camera_matrix'], calibration_left['dist_coeffs'], calibration_right['camera_matrix'], calibration_right['dist_coeffs'], self.imageShape["depth_left"][:2],
      rot_matrix, trans_matrix
    )

    return rot_matrix, trans_matrix
  
  def getReprojectionError(self, corners, corner_ids, camera_matrix, distortion_coeff, image, save_loc, save_name):
    total_error = 0
    total_points = 0
    all_obj_points = self.board.getChessboardCorners()
    
    relevent_points = np.array([all_obj_points[id] for id in corner_ids], dtype=np.float32)
    _, rvecs, tvecs = cv2.solvePnP(relevent_points, corners, camera_matrix, distortion_coeff)

    projected_points, _ = cv2.projectPoints(relevent_points, rvecs, tvecs, camera_matrix, distortion_coeff)

    if projected_points is not None and corner_ids is not None and len(projected_points) > 0 and image is not None:
      projected_corners_image = image.copy()
      cv2.aruco.drawDetectedCornersCharuco(projected_corners_image, projected_points, corner_ids, (0, 0, 255))

      if not os.path.isdir(save_loc): os.makedirs(save_loc)
      cv2.imwrite(os.path.join(save_loc, save_name + '.jpg'), projected_corners_image)

    error = cv2.norm(corners, projected_points, cv2.NORM_L2) / len(projected_points)
    total_error += error
    total_points += 1

    mean_error = total_error / total_points
    return mean_error, rvecs, tvecs