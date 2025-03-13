import numpy as np
import cv2
import pyrealsense2 as rs
import os
from .charuco_calibration import CharucoCalibrate as CC

class RealSenseCameraData:
  def __init__(self):
    self.pipeline = rs.pipeline()
    self.config = rs.config()
    self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    self.config.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
    self.config.enable_stream(rs.stream.infrared, 2, 640, 480, rs.format.y8, 30)

  def take_photos(self, image_save_path: str, returnCornerdata: callable = None, ):
    self.pipeline.start(self.config)

    imgCount = 0
    while True:
      frames = self.pipeline.wait_for_frames()
      depth_frame = frames.get_depth_frame()
      color_frame = frames.get_color_frame()
      left_depth = frames.get_infrared_frame(1)  # Left IR image
      right_depth = frames.get_infrared_frame(2)  # Right IR image
      
      if not depth_frame or not color_frame or not left_depth or not right_depth:
        continue
      
      depth_image = np.asanyarray(depth_frame.get_data())
      color_image = np.asanyarray(color_frame.get_data())
      depth_left_image = np.asanyarray(left_depth.get_data())
      depth_right_image = np.asanyarray(right_depth.get_data())

      depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)

      images = np.hstack((color_image, depth_colormap))
      
      cv2.imshow('RealSense Stream', images)
      
      if cv2.waitKey(1) & 0xFF == ord('q'):
        self.pipeline.stop()
        cv2.destroyAllWindows()
        break

      if cv2.waitKey(33) == ord(' '):
        print("take photo")
        if not os.path.isdir(image_save_path): os.mkdir(image_save_path)
        imgCount += 1
        
        streamTypes = {
          "color": color_image,
          # "depth_combined": depth_image,
          "depth_left": depth_left_image,
          "depth_right": depth_right_image,
        }

        for type, image in streamTypes.items():
          saveDir = os.path.join(image_save_path, type)
          if not os.path.isdir(saveDir): os.mkdir(saveDir)
          cv2.imwrite(os.path.join(saveDir, (str(imgCount) + '.jpg')), image)

          calibrator = CC()
          if returnCornerdata:
            corners, corner_ids, marked_img = calibrator.getCornersAndIds(image)
            marked_dir = saveDir + '/marked'
            if not os.path.isdir(marked_dir): os.mkdir(marked_dir)
            cv2.imwrite(os.path.join((saveDir + '/marked'), (str(imgCount) + '.jpg')), marked_img)
            returnCornerdata(corners, corner_ids, type)
 