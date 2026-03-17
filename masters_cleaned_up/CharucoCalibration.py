import numpy as np
import cv2, os, time
from utils import alignment
import RealsenseCameraData

class CharucoCalibrate:
  def __init__(
    self,
    ARUCO_DICT=cv2.aruco.DICT_6X6_250,
    SQUARES_VERTICALLY=7,
    SQUARES_HORIZONTALLY=5,
    SQUARE_LENGTH=49,
    MARKER_LENGTH=19,
    LENGTH_PX=1500,
    MARGIN_PX=20,
    SAVE_NAME="charuco_marker.png",
    CHARUCO_PARAMS=None,
  ):
    self.ARUCO_DICT = ARUCO_DICT
    self.SQUARES_VERTICALLY = SQUARES_VERTICALLY
    self.SQUARES_HORIZONTALLY = SQUARES_HORIZONTALLY
    self.SQUARE_LENGTH = SQUARE_LENGTH
    self.MARKER_LENGTH = MARKER_LENGTH
    self.LENGTH_PX = LENGTH_PX
    self.MARGIN_PX = MARGIN_PX
    self.SAVE_NAME = SAVE_NAME
    
    
    if CHARUCO_PARAMS is None:
      try:
        params = cv2.aruco.DetectorParameters_create()
      except AttributeError:
        params = cv2.aruco.DetectorParameters()
    self.CHARUCO_PARAMS = params

    self.ARUCO_DICT_OBJECT = cv2.aruco.Dictionary_get(ARUCO_DICT)
    
    self.BOARD = cv2.aruco.CharucoBoard_create(
      SQUARES_VERTICALLY, SQUARES_HORIZONTALLY,
      SQUARE_LENGTH,
      MARKER_LENGTH,
      self.ARUCO_DICT_OBJECT
    )
    
  def getBoard(self):
    size_ratio = self.SQUARES_HORIZONTALLY / self.SQUARES_VERTICALLY
    board_img = self.BOARD.draw(
      (self.LENGTH_PX, int(self.LENGTH_PX*size_ratio)), 
      marginSize=self.MARGIN_PX
    )
      
    return board_img

  def getCornersAndIds(self, image, show : bool = False):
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

    if marker_ids is not None and len(marker_ids) > 0:
      _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners, marker_ids, gray, self.BOARD
      )

      # Check if charuco_corners is valid before drawing
      if (
        charuco_corners is not None
        and charuco_ids is not None
        and len(charuco_corners) > 0
      ):
        cv2.aruco.drawDetectedCornersCharuco(img_copy, charuco_corners, charuco_ids)

      cv2.aruco.drawDetectedMarkers(img_copy, marker_corners, marker_ids)
      
      if show:
        print("SHOW MARKERS")
        cv2.imshow("Charuco Makers", img_copy)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
      
      return charuco_corners, charuco_ids, marker_corners, marker_ids
    return None, None, None, None
  
  def getCameraExtrinsics(self, color_image, camera_matrix, distortion_coeff):
    _, _, charuco_corners, charuco_corner_ids, _ = self.getCornersAndIds(color_image)

    rvec = np.empty(1)
    tvec = np.empty(1)
    _, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
      charuco_corners, charuco_corner_ids, self.BOARD, 
      camera_matrix, distortion_coeff, rvec, tvec
    )
    
    return rvec, tvec