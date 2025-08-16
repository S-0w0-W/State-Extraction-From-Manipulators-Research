import cv2
import numpy as np
import os

rgb_dir = '/home/anyone/Documents/masters/object_detection/images/training/green_screen_top_left/rgb'
for fname in os.listdir(rgb_dir):
  if not fname.endswith(".png") and not fname.endswith(".jpg"):
    continue
  
  img_dir = os.path.join(rgb_dir, fname)
  img = cv2.imread(img_dir, cv2.IMREAD_COLOR) 
  img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

  cv2.imwrite(img_dir, img)