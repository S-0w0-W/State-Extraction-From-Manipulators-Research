import numpy as np
import cv2
import pyrealsense2 as rs
import os
from PIL import Image

class RealSenseCameraData:
  def __init__(self):
    self.pipeline = rs.pipeline()
    self.config = rs.config()
    self.config.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 15)
    self.config.enable_stream(rs.stream.infrared, 1, 1920, 1080, rs.format.y8, 15)
    self.config.enable_stream(rs.stream.infrared, 2, 1920, 1080, rs.format.y8, 15)

  def take_photos(self, handleImage: callable, save_loc: str = None):
    pipeline_profile = self.pipeline.start(self.config)
    
    device = pipeline_profile.get_device()
    depth_sensor = device.query_sensors()[0]
    set_emitter = 0
    depth_sensor.set_option(rs.option.emitter_enabled, set_emitter)

    imgCount = 0
    while True:
      frames = self.pipeline.wait_for_frames()
      # depth_frame = frames.get_depth_frame()
      color_frame = frames.get_color_frame()
      left_depth = frames.get_infrared_frame(1)  # Left IR image
      right_depth = frames.get_infrared_frame(2)  # Right IR image
      
      if not color_frame or not left_depth or not right_depth:
        continue
      
      # depth_image = np.asanyarray(depth_frame.get_data())
      color_image = np.asanyarray(color_frame.get_data())
      depth_left_image = np.asanyarray(left_depth.get_data())
      depth_right_image = np.asanyarray(right_depth.get_data())

      # depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
      depth_left_image_rgb = cv2.cvtColor(depth_left_image, cv2.COLOR_GRAY2RGB)
      depth_right_image_rgb = cv2.cvtColor(depth_right_image, cv2.COLOR_GRAY2RGB)
      depth_images = np.hstack((depth_left_image_rgb, depth_right_image_rgb))


      depthWidth = 400
      depth_images = cv2.resize(depth_images, (depthWidth*2, 400))
      display_color_image = cv2.resize(color_image, (depthWidth*2, 400))
      preview_frame = np.vstack((display_color_image, depth_images))
      cv2.imshow('RealSense Stream', preview_frame)
      
      if cv2.waitKey(1) & 0xFF == ord('q'):
        self.pipeline.stop()
        cv2.destroyAllWindows()
        break

      if cv2.waitKey(33) == ord(' '):
        if save_loc and not os.path.isdir(save_loc): os.makedirs(save_loc)
        imgCount += 1
        print("take photo " + str(imgCount))
        
        streamTypes = {
          "color": color_image,
          # "depth_combined": depth_image,
          "depth_left": depth_left_image,
          "depth_right": depth_right_image,
        }

        for type, image in streamTypes.items():
          handleImage(type, image)

          saveDir = os.path.join(save_loc, type)
          if save_loc:
            if not os.path.isdir(saveDir) : os.makedirs(saveDir)
            cv2.imwrite(os.path.join(saveDir, (str(imgCount) + '.jpg')), image)
  
  def use_images(self, type_entry, returnCornerdata: callable = None):
    image_dir = type_entry.path
    for image_entry in os.scandir(image_dir):
      # print(image_entry)
      if image_entry.is_file():
        print(image_entry)
        im = np.asanyarray(Image.open(image_entry.path))
        returnCornerdata(type_entry.name, im)
        # marked_dir = image_dir + '/after_calibrate'
        # if not os.path.isdir(marked_dir): os.mkdir(marked_dir)
        # corners, corner_ids  = calibrator.getCornersAndIds(type_entry.name, im, save_loc, image_entry.name)
        # returnCornerdata(corners, corner_ids, type_entry.name)