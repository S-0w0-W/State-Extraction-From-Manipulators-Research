import numpy as np
import cv2
import pyrealsense2 as rs
import os
from PIL import Image

class RealSenseCamera:
  def __init__(
    self,
    serial,
  ):
    self.serial = serial
    self.config = None
    self.pipeline = None
    self.profile = None
    self.camera_matrix = None
    self.distortion_coeffs = None
  
  def init(self, resolution=(1280, 720), fps=30):
    self.buildConfig(resolution, fps)
    self.startPipeline()
  
  def buildConfig(self, resolution=(1920, 1080), fps=15):
    config = rs.config()
    config.enable_device(self.serial)
    config.enable_stream(rs.stream.color, *resolution, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, *resolution, rs.format.z16, fps)
    config.enable_stream(rs.stream.infrared, 1, *resolution, rs.format.y8, fps)
    config.enable_stream(rs.stream.infrared, 2, *resolution, rs.format.y8, fps)
    
    self.config = config
    return config
  
  def startPipeline(self):
    config = self.config or self.buildConfig()
    self.pipeline = rs.pipeline()
    profile = self.pipeline.start(config)
    
    color_profile = profile.get_stream(rs.stream.color)
    color_video_profile = color_profile.as_video_stream_profile()
    color_intrinsics = color_video_profile.get_intrinsics()
    
    camera_matrix = np.array([
      [color_intrinsics.fx, 0, color_intrinsics.ppx],
      [0, color_intrinsics.fy, color_intrinsics.ppy],
      [0, 0, 1]
    ], dtype=np.float64)
    
    dist_coeffs = np.array(color_intrinsics.coeffs[:5], dtype=np.float64).reshape(1, -1)
    
    self.profile = profile
    self.camera_matrix = camera_matrix
    self.distortion_coeffs = dist_coeffs
  
  def getFrame(self, include_ir: bool = False):
    if self.profile is None or self.pipeline is None:
      raise ValueError("run <init> function first")
    
    if include_ir:
      camera_device = self.profile.get_device()
      depth_sensor = camera_device.query_sensors()[0]
      depth_sensor.set_option(rs.option.emitter_enabled, 1)

    camera_device = self.profile.get_device()
    frames = self.pipeline.wait_for_frames()
    align = rs.align(rs.stream.color)
    aligned_frames = align.process(frames)

    color_image = None
    depth_image = None
    left_ir_image = None
    right_ir_image = None
    
    # RGB
    color_frame = aligned_frames.get_color_frame()
    color_image = np.asanyarray(color_frame.get_data())
    
    # depth
    depth_frame = aligned_frames.get_depth_frame()
    depth_scale = camera_device.first_depth_sensor().get_depth_scale()
    raw_depth_frame = np.asanyarray(depth_frame.get_data())
    depth_image = (raw_depth_frame.astype(np.float32) * depth_scale * 1000.0).astype(np.uint16)
    
    # infrared
    if include_ir:
      left_ir_frame = frames.get_infrared_frame(1)  # Left IR image
      left_ir_image = cv2.cvtColor(left_ir_frame, cv2.COLOR_GRAY2RGB)

      right_ir_frame = frames.get_infrared_frame(2)  # Right IR image
      right_ir_image = cv2.cvtColor(right_ir_frame, cv2.COLOR_GRAY2RGB)
      
    return color_image, depth_image, left_ir_image, right_ir_image

class MultiRealSenseCameras:
  def __init__(
    self,
  ):
    self.devices : list[RealSenseCamera] = []
  
  def initialise(self, resolution=(1280, 720), fps=30):
    ctx = rs.context()
    for device in ctx.devices:
      serial = device.get_info(rs.camera_info.serial_number)
      
      cam_instance = RealSenseCamera(serial)
      cam_instance.init(resolution, fps)
      
      self.devices.append(cam_instance) 
      
  def getAllDeviceFrames(self):
    all_device_frames = {}
    for device in self.devices:
      device_frame = device.getFrame()
      all_device_frames[device.serial] = device_frame
    
    return all_device_frames
  
  def stopAllDevices(self):
    for device in self.devices:
      device.pipeline.stop()