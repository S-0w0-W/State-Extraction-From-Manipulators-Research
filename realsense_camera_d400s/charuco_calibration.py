import numpy as np
import cv2

class CharucoCalibrate:
  def __init__(
    self,
    ARUCO_DICT = cv2.aruco.DICT_6X6_250,
    SQUARES_VERTICALLY = 7,
    SQUARES_HORIZONTALLY = 5,
    SQUARE_LENGTH = 0.03,
    MARKER_LENGTH = 0.015,
    LENGTH_PX = 1920,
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
    self.imageShape = []


  def show_board(self):
    size_ratio = self.SQUARES_HORIZONTALLY / self.SQUARES_VERTICALLY
    board_img = cv2.aruco.CharucoBoard.generateImage(self.board, (self.LENGTH_PX, int(self.LENGTH_PX*size_ratio)), marginSize=self.MARGIN_PX)
    cv2.imshow("Charuco_board", board_img)
  
  def getCornersAndIds(self, image):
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

    self.imageShape = img_copy.shape

    if len(marker_corners) > 0:
      _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners, marker_ids, gray, self.board
      )

      # Check if charuco_corners is valid before drawing
      if charuco_corners is not None and charuco_ids is not None and len(charuco_corners) > 0:
        print(charuco_corners, charuco_ids)
        cv2.aruco.drawDetectedCornersCharuco(img_copy, charuco_corners, charuco_ids)

      cv2.aruco.drawDetectedMarkers(img_copy, marker_corners, marker_ids)
      return marker_corners, marker_ids, img_copy

    return [], [], img_copy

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
  
  def get_calibration(self, all_corners, all_corner_ids):
    camera_matrix
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
      all_corners,
      all_corner_ids,
      self.board,
      self.imageShape,
      camera_matrix,
      dist_coeffs
    )
    return ret, camera_matrix, dist_coeffs, rvecs, tvecs