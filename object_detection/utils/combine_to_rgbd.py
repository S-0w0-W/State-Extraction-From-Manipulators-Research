import cv2
import numpy as np
import os

images_path = "/home/anyone/Documents/masters/object_detection/images/training/front_left"
rgb_dir = images_path + "/rgb"
depth_dir = images_path + "/depth"
rgbd_path = images_path + "/rgbd"

os.makedirs(rgbd_path, exist_ok=True)

for fname in os.listdir(rgb_dir):
  if not fname.endswith(".png") and not fname.endswith(".jpg"):
    continue

  rgb = cv2.imread(os.path.join(rgb_dir, fname), cv2.IMREAD_COLOR)  # H x W x 3
  depth = cv2.imread(os.path.join(depth_dir, fname), cv2.IMREAD_UNCHANGED)  # H x W (grayscale)

  if depth.ndim == 2:
    depth = np.expand_dims(depth, axis=2)  # H x W x 1

  rgbd = np.concatenate((rgb, depth), axis=2)  # H x W x 4
  print(rgbd.shape)

  # Save as numpy for simplicity
  np.save(os.path.join(rgbd_path, fname.replace(".png", ".npy")), rgbd)