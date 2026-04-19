import open3d as o3d
import numpy as np
from scipy.spatial.transform import Rotation
from typing import List, Dict, Tuple
import os, copy
from collections import defaultdict

def getModelsFromDir(DIR: str, scale:float = 10.5, turn_to_pcd:bool = False, flatten:bool = False):
  origin = [0, 0, 0]
  models = defaultdict(dict) if not flatten else []
  for model_entry in os.scandir(DIR):
    if model_entry.is_file():
      filename_with_extension = os.path.basename(model_entry.path)  # Extracts "document.pdf"
      filename_without_extension = os.path.splitext(filename_with_extension)[0] # Splits and takes the first element
      color, part = filename_without_extension.split('_')

      mesh = o3d.io.read_triangle_mesh(model_entry.path)
      R = mesh.get_rotation_matrix_from_xyz((0, np.pi, 0))
      mesh.rotate(R, center=origin)
      mesh.scale(scale, center=origin)

      if turn_to_pcd: mesh = mesh.sample_points_uniformly(number_of_points=5000)

      if flatten:
        mesh_obj = {}
        mesh_obj['path'] = color, part
        mesh_obj['model'] = mesh
        models.append(mesh_obj)
      else:
        models[color][part] = mesh

  return models

def has_overlap(mask, x, y, radius):
  """
  mask   : 2D numpy array (uint8 or bool)
  x, y   : pixel coordinate (col, row)
  radius : half-width of square region
  """
  h, w = mask.shape

  # Clip region so it stays inside image
  x1 = max(x - radius, 0)
  x2 = min(x + radius, w - 1)
  y1 = max(y - radius, 0)
  y2 = min(y + radius, h - 1)

  region = mask[y1:y2+1, x1:x2+1]
  return np.any(region)   # True if any overlap
