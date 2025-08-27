import numpy as np
import cv2
import pyrealsense2 as rs
import os
from PIL import Image

class RealSenseCameraData:
  # device info
  SERIAL_KEY = 'serial'
  CONFIG_KEY = 'config'
  PIPELINE_KEY = 'pipeline'
  PIPELINE_PROFILE_KEY = 'pipeline_profile'
  CAMERA_MATRIX_KEY = 'camera_matrix'
  DISTORTION_COEFFS_KEY = 'distortion_coeffs'

  def __init__(
    self,
    NUM_IMAGE = 24
  ):
    self.devices = {}
    ctx = rs.context()
    for device in ctx.devices:
      device_obj = {}

      # serial number
      serial = device.get_info(rs.camera_info.serial_number)
      device_obj[self.SERIAL_KEY] = serial

      # pipeline
      pipeline = rs.pipeline()
      device_obj[self.PIPELINE_KEY] = pipeline

      self.devices[serial] = device_obj

    self.NUM_IMAGE = NUM_IMAGE

  def build_config(self, serial, resolution=(1920, 1080), fps=15):
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, *resolution, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, *resolution, rs.format.z16, fps)
    config.enable_stream(rs.stream.infrared, 1, *resolution, rs.format.y8, fps)
    config.enable_stream(rs.stream.infrared, 2, *resolution, rs.format.y8, fps)
    return config
    
  def get_frames(self, include_ir: bool = False):
    device_frames = {}
    for serial, device in self.devices.items():
      if include_ir:
        camera_device = device[self.PIPELINE_PROFILE_KEY].get_device()
        depth_sensor = camera_device.query_sensors()[0]
        depth_sensor.set_option(rs.option.emitter_enabled, 1)

      frames = device[self.PIPELINE_KEY].wait_for_frames()
      align = rs.align(rs.stream.color)

      aligned_frames = align.process(frames)

      images = {}
      # RGB
      color_frame = aligned_frames.get_color_frame()
      images["color_image"] = np.asanyarray(color_frame.get_data())
      # depth
      depth_frame = aligned_frames.get_depth_frame()
      depth_scale = device[self.PIPELINE_KEY].get_active_profile().get_device().first_depth_sensor().get_depth_scale()
      raw_depth_frame = np.asanyarray(depth_frame.get_data())
      depth_mm = (raw_depth_frame.astype(np.float32) * depth_scale * 1000.0).astype(np.uint16)
      images["depth_image"] = depth_mm
      # infrared
      if include_ir:
        left_ir_frame = frames.get_infrared_frame(1)  # Left IR image
        images["left_ir_image"] = cv2.cvtColor(left_ir_frame, cv2.COLOR_GRAY2RGB)

        right_ir_frame = frames.get_infrared_frame(2)  # Right IR image
        images["left_ir_image"] = cv2.cvtColor(right_ir_frame, cv2.COLOR_GRAY2RGB)
      
      device_frames[serial] = images

    return device_frames
  
  def start_all_pipelines(self, resolution=(1280, 720), fps=30):
    for serial, device in self.devices.items():
      # Build config fresh per device
      config = self.build_config(device[self.SERIAL_KEY], resolution, fps)
      profile = device[self.PIPELINE_KEY].start(config)
      device[self.PIPELINE_PROFILE_KEY] = profile

      color_profile = profile.get_stream(rs.stream.color)
      color_video_profile = color_profile.as_video_stream_profile()
      color_intrinsics = color_video_profile.get_intrinsics()
      print(color_intrinsics.coeffs)

      camera_matrix = camera_matrix = np.array([
        [color_intrinsics.fx, 0, color_intrinsics.ppx],
        [0, color_intrinsics.fy, color_intrinsics.ppy],
        [0, 0, 1]
      ], dtype=np.float64)

      dist_coeffs = np.array(color_intrinsics.coeffs[:5], dtype=np.float64).reshape(1, -1)

      device[self.CAMERA_MATRIX_KEY] = camera_matrix
      device[self.DISTORTION_COEFFS_KEY] = dist_coeffs
      
      print("Color Intrinsics:", color_intrinsics)
      print("Color Intrinsics:", camera_matrix)

  
  def stop_all_pipelines(self):
    for serial, device in self.devices.items():
      device[self.PIPELINE_KEY].stop()

  def take_photos(self, handleImage: callable, save_loc: str = None, organize = True):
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
      
      if cv2.waitKey(1) & 0xFF == ord('q') or imgCount >= self.NUM_IMAGE:
        self.pipeline.stop()
        cv2.destroyAllWindows()
        break

      if cv2.waitKey(33) == ord(' '):
        if save_loc and not os.path.isdir(save_loc): os.makedirs(save_loc)
        print(save_loc)
        imgCount += 1
        print("take photo " + str(imgCount))
        
        streamTypes = {
          "color": color_image,
          # "depth_combined": depth_image,
          "depth_left": depth_left_image,
          "depth_right": depth_right_image,
        }

        for type, image in streamTypes.items():
          handleImage(type, image, save_loc)

          saveDir = os.path.join(save_loc, type)
          if save_loc and organize:
            if not os.path.isdir(saveDir) : os.makedirs(saveDir)
            cv2.imwrite(os.path.join(saveDir, (str(imgCount) + '.jpg')), image)
          elif save_loc:
            cv2.imwrite(os.path.join(save_loc, (str(imgCount) + type + '.jpg')), image)
  
  def use_images(self, type_entry, returnCornerdata: callable = None):
    image_dir = type_entry.path
    for image_entry in os.scandir(image_dir):
      # print(image_entry)
      if image_entry.is_file():
        print(image_entry)
        im = np.asanyarray(Image.open(image_entry.path))
        returnCornerdata(type_entry.name, im)

  def showArucoMarkerPose(self):
    self.config.enable_stream(rs.stream.infrared, 1, 1280, 720, rs.format.y8, 30)
    self.config.enable_stream(rs.stream.infrared, 2, 1280, 720, rs.format.y8, 30)
    self.config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    self.config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    pipeline_profile = self.pipeline.start(self.config)
    
    device = pipeline_profile.get_device()
    depth_sensor = device.query_sensors()[0]
    set_emitter = 0
    depth_sensor.set_option(rs.option.emitter_enabled, set_emitter)

    # Create an align object
    # rs.align allows us to perform alignment of depth frames to others frames
    # The "align_to" is the stream type to which we plan to align depth frames.
    align_to = rs.stream.color
    align = rs.align(align_to)

    imgCount = 0
    while True:
      frames = self.pipeline.wait_for_frames()
      aligned_frames = align.process(frames)
      depth_frame = aligned_frames.get_depth_frame()
      color_frame = aligned_frames.get_color_frame()
      
      if not color_frame or not depth_frame:
        continue

      depth_image = np.asanyarray(depth_frame.get_data())
      color_image = np.asanyarray(color_frame.get_data())

      # # Remove background - Set pixels further than clipping_distance to grey
      # grey_color = 153
      # depth_image_3d = np.dstack((depth_image,depth_image,depth_image)) #depth image is 1 channel, color is 3 channels
      # depth_image_3d = np.where((depth_image_3d > 40000) | (depth_image_3d <= 0), grey_color, color_image)

      # Render images:
      #   depth align to color on left
      #   depth on right
      depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)

      depthWidth = 400
      display_color_image = cv2.resize(color_image, (depthWidth*2, 400))
      display_depth_image = cv2.resize(depth_colormap, (depthWidth*2, 400))
      preview_frame = np.vstack((display_color_image, display_depth_image))
      cv2.imshow('RealSense Stream', preview_frame)

      if cv2.waitKey(1) & 0xFF == ord('q') or imgCount >= self.NUM_IMAGE:
        self.pipeline.stop()
        cv2.destroyAllWindows()
        break
      
      if cv2.waitKey(33) == ord(' '):
        return color_image, depth_image