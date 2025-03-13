import pyrealsense2 as rs
import numpy as np
import cv2
import os

RBG_IMAGE_PATH = '/home/anyone/Documents/masters/raw_rgb'
DEPTH_IMAGE_PATH = '/home/anyone/Documents/masters/raw_depth'

#  charuco params
ARUCO_DICT = cv2.aruco.DICT_6X6_250
SQUARES_VERTICALLY = 7
SQUARES_HORIZONTALLY = 5
SQUARE_LENGTH = 0.03
MARKER_LENGTH = 0.015
LENGTH_PX = 1920   # total length of the page in pixels
MARGIN_PX = 20    # size of the margin in pixels
SAVE_NAME = 'ChArUco_Marker.png'
CHARUCO_DICT = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
CHARUCO_PARAMS = cv2.aruco.DetectorParameters()

class test:
  def __init__(
    self,
    test_int: int
  ):
    self.test = test_int * 5

def draw_depth(depth_array):
  print(depth_array.shape)
  print(cv2.convertScaleAbs(depth_array, alpha=0.03))
  depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_array, alpha=0.03), cv2.COLORMAP_RAINBOW)
  cv2.imshow('depth', depth_colormap)

def showCharuco():
  dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
  charuco_board = cv2.aruco.CharucoBoard((SQUARES_VERTICALLY, SQUARES_HORIZONTALLY), SQUARE_LENGTH, MARKER_LENGTH, dictionary)
  size_ratio = SQUARES_HORIZONTALLY / SQUARES_VERTICALLY
  img = cv2.aruco.CharucoBoard.generateImage(charuco_board, (LENGTH_PX, int(LENGTH_PX*size_ratio)), marginSize=MARGIN_PX)
  cv2.imshow("img", img)
  return charuco_board

def detect_marker(image, board):
  marker_corners, marker_ids, rejected_corners = cv2.aruco.detectMarkers(image, CHARUCO_DICT, parameters=CHARUCO_PARAMS)
  cv2.aruco.refineDetectedMarkers(image, board, marker_corners, marker_ids, rejected_corners)

  # Refine the corner points using the Charuco board
  _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(marker_corners, marker_ids, image, board)
  
  img_copy = image.copy()
  if len(marker_corners) > 0:
      # Draw the Charuco board corners
      cv2.aruco.drawDetectedMarkers(img_copy, marker_corners, marker_ids)
      cv2.aruco.drawDetectedCornersCharuco(img_copy, charuco_corners, charuco_ids)

      # Add detected corners and ids to lists
      # all_corners.append(charuco_corners)
      # all_ids.append(charuco_ids)

  # images = np.hstack((img_copy, img_copy2))
  cv2.imshow('RealSense Stream', img_copy)



def main():
  # Configure depth and color streams
  pipeline = rs.pipeline()
  config = rs.config()
  config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
  config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
  config.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
  config.enable_stream(rs.stream.infrared, 2, 640, 480, rs.format.y8, 30)
  
  # Start streaming
  pipeline.start(config)
  
  imgCount = 0

  board = showCharuco()

  try:
    while True:
      # Wait for a coherent pair of frames: depth and color
      frames = pipeline.wait_for_frames()
      depth_frame = frames.get_depth_frame()
      color_frame = frames.get_color_frame()
      left_depth = frames.get_infrared_frame(1)  # Left IR image
      right_depth = frames.get_infrared_frame(2)  # Right IR image
      
      if not depth_frame or not color_frame or not left_depth or not right_depth:
        continue
      
      # Convert images to numpy arrays
      depth_image = np.asanyarray(depth_frame.get_data())
      color_image = np.asanyarray(color_frame.get_data())
      depth_left_image = np.asanyarray(left_depth.get_data())
      depth_right_image = np.asanyarray(right_depth.get_data())
      
      # Apply colormap on depth image (optional, for visualization only)
      depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
      # left_depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_left_image, alpha=0.03), cv2.COLORMAP_JET)
      # right_depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_right_image, alpha=0.03), cv2.COLORMAP_JET)

      # Stack both images horizontally
      images = np.hstack((depth_left_image, depth_right_image))
      
      # Show images
      cv2.imshow('RealSense Stream', images)

      # Break the loop if 'q' is pressed
      if cv2.waitKey(1) & 0xFF == ord('q'):
        break
      
      if cv2.waitKey(33) == ord(' '):
        imgCount += 1
        # cv2.imwrite(os.path.join(RBG_IMAGE_PATH , (str(imgCount) + '.jpg')), color_image)
        # cv2.imwrite(os.path.join(DEPTH_IMAGE_PATH , (str(imgCount) + '.jpg')), depth_colormap)

        # draw_depth(depth_image)

        detect_marker(color_image, board)

  finally:
    # Stop streaming
    pipeline.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
