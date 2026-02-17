import open3d as o3d
import numpy as np
from scipy.spatial.transform import Rotation
from typing import List, Dict, Tuple
import os, copy
from collections import defaultdict

class ColorICP:
  def __init__(self, voxel_size: float = 0.02):
    """
    Initialize Color ICP processor
    
    Args:
        voxel_size: Voxel size for downsampling (smaller = more detail, slower)
    """
    self.voxel_size = voxel_size
      
  def load_ply_model(self, filepath: str) -> o3d.geometry.PointCloud:
    """Load a colored PLY file"""
    pcd = o3d.io.read_point_cloud(filepath)
    if len(pcd.points) == 0:
        raise ValueError(f"Failed to load point cloud from {filepath}")
    return pcd

  def preprocess_pointcloud(self, pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    """Downsample and estimate normals"""
    # Downsample
    pcd_down = pcd.voxel_down_sample(self.voxel_size)
    
    # Estimate normals
    pcd_down.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=self.voxel_size * 2, max_nn=30
        )
    )
      
    return pcd_down

  def apply_initial_transformation(self, pcd: o3d.geometry.PointCloud, transformation: np.ndarray) -> o3d.geometry.PointCloud:
    """Apply initial transformation matrix to point cloud"""
    pcd_transformed = pcd.copy()
    pcd_transformed.transform(transformation)
    return pcd_transformed
  
def preprocess_pointcloud(pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
  """Downsample and estimate normals"""
  # Downsample
  pcd_down = pcd.voxel_down_sample(0.02)
  
  # Estimate normals
  pcd_down.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(
      radius=0.02 * 2, max_nn=30
    )
  )
  
  return pcd_down

def run_color_icp(
  source: o3d.geometry.PointCloud, 
  target: o3d.geometry.PointCloud,
  max_iterations: int = 20,
  relative_fitness: float = 1e-4,
  relative_rmse: float = 1e-4
  ) -> o3d.pipelines.registration.RegistrationResult:
  """
  Run Color ICP registration
  
  Args:
    source: Source point cloud (model)
    target: Target point cloud 
    max_iterations: Maximum ICP iterations
    relative_fitness: Convergence criteria for fitness
    relative_rmse: Convergence criteria for RMSE
      
  Returns:
    Registration result with transformation matrix
  """
  print(source.has_normals(), source.has_colors())
  print(target.has_normals(), target.has_colors())

  # Color ICP requires both geometry and color information
  criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
    relative_fitness=relative_fitness,
    relative_rmse=relative_rmse,
    max_iteration=max_iterations
  )
  
  # Run Color ICP
  result = o3d.pipelines.registration.registration_colored_icp(
    source, target,
    max_correspondence_distance=3,
    criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30)
  )
  
  return result

def create_transformation_matrix(
  translation: List[float] = [0, 0, 0],
  rotation: List[float] = [0, 0, 0], 
  rotation_format: str = 'euler_xyz_deg',
  scale: List[float] = [1, 1, 1]
  ) -> np.ndarray:
  """
  Create a 4x4 transformation matrix from translation, rotation, and scale
  
  Args:
      translation: [x, y, z] translation
      rotation: Rotation in specified format
      rotation_format: 'euler_xyz_deg', 'euler_xyz_rad', 'quaternion', 'matrix'
      scale: [sx, sy, sz] scale factors
      
  Returns:
      4x4 transformation matrix
  """
  # Create 4x4 identity matrix
  transform = np.eye(4)
  
  # Handle rotation
  if rotation_format == 'euler_xyz_deg':
    rot_matrix = Rotation.from_euler('xyz', rotation, degrees=True).as_matrix()
  elif rotation_format == 'euler_xyz_rad':
    rot_matrix = Rotation.from_euler('xyz', rotation, degrees=False).as_matrix()
  elif rotation_format == 'quaternion':
    # Quaternion format: [x, y, z, w] or [w, x, y, z]
    rot_matrix = Rotation.from_quat(rotation).as_matrix()
  elif rotation_format == 'matrix':
    rot_matrix = np.array(rotation)
  else:
    raise ValueError(f"Unknown rotation format: {rotation_format}")
  
  # Apply scale to rotation matrix
  scale_matrix = np.diag(scale)
  combined_matrix = rot_matrix @ scale_matrix
  
  # Set rotation+scale part (top-left 3x3)
  transform[:3, :3] = combined_matrix
  
  # Set translation part (last column, first 3 rows)
  transform[:3, 3] = translation
  
  return transform

def GetFingerModelsFromDir(DIR: str, scale:float = 10.5, turn_to_pcd:bool = False, flatten:bool = False, hard_code_init:bool = False):
  origin = [0, 0, 0]
  models = defaultdict(dict) if not flatten else []
  for model_entry in os.scandir(DIR):
    if model_entry.is_file():
      filename_with_extension = os.path.basename(model_entry.path)  # Extracts "document.pdf"
      filename_without_extension = os.path.splitext(filename_with_extension)[0] # Splits and takes the first element
      color, part = filename_without_extension.split('_')
      # if part != 'bot': continue
      mesh = o3d.io.read_triangle_mesh(model_entry.path)
      R = mesh.get_rotation_matrix_from_xyz((0, np.pi, 0))
      mesh.rotate(R, center=origin)
      mesh.scale(scale, center=origin)

      center = mesh.get_center()
      print(part)
      if not hard_code_init:
        translation_vector = -center + getPartOffsetTranslation(part)
        mesh.translate(translation_vector)

      if turn_to_pcd: mesh = mesh.sample_points_uniformly(number_of_points=5000)

      if flatten:
        mesh_obj = {}
        mesh_obj['path'] = color, part
        mesh_obj['model'] = mesh
        models.append(mesh_obj)
      else:
        models[color][part] = mesh

  return models

def align_model_to_pointcloud_icp(model_mesh, target_pointcloud, use_point_to_plane=False, initial_translate=None):
  """
  Align 3D model to point cloud using ICP
  """

  # Convert mesh to point cloud if needed
  if isinstance(model_mesh, o3d.geometry.TriangleMesh):
    model_pcd = model_mesh.sample_points_uniformly(number_of_points=5000)
  else:
    model_pcd = model_mesh
  
  method = o3d.pipelines.registration.TransformationEstimationPointToPoint()
  if use_point_to_plane:
    voxel_size = 0.5
    model_pcd.estimate_normals(
      search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30)
    )
    method = o3d.pipelines.registration.TransformationEstimationPointToPlane()

  # Apply initial transformation if provided
  if initial_translate is not None:
    current_center = model_pcd.get_center()
    translation = initial_translate - current_center
    model_pcd.translate(translation)
  transforms = []
  # ICP registration
  distance_threshold = 5  # Distance threshold
  reg_p2p = o3d.pipelines.registration.registration_icp(
    model_pcd, target_pointcloud, distance_threshold,
    estimation_method=method,
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
  )
  transforms.append(reg_p2p.transformation)
  model_pcd.transform(reg_p2p.transformation)

  # ICP registration
  # distance_threshold = 1  # Distance threshold
  # reg_p2p = o3d.pipelines.registration.registration_icp(
  #   model_pcd, target_pointcloud, distance_threshold, reg_p2p.transformation,
  #   estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
  #   criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=1000)
  # )
  # transforms.append(reg_p2p.transformation)
  # model_pcd.transform(reg_p2p.transformation)

  model_pcd.paint_uniform_color([1, 0, 0])
  return transforms, model_pcd

def align_model_to_pointcloud_icp_sel(
    model_mesh,
    target_pointcloud,
    icp_method='point',
    initial_translate=None,
    voxel_size=2
):
    import copy
    import numpy as np
    import open3d as o3d

    target_pcd = copy.deepcopy(target_pointcloud)

    # Convert mesh → point cloud if needed
    if isinstance(model_mesh, o3d.geometry.TriangleMesh):
        model_pcd = model_mesh.sample_points_uniformly(number_of_points=8000)
    else:
        model_pcd = copy.deepcopy(model_mesh)

    # Optional initial translation
    if initial_translate is not None:
        translation = initial_translate - model_pcd.get_center()
        model_pcd.translate(translation)

    # Estimate normals if needed
    def ensure_normals(pcd):
        if not pcd.has_normals():
            pcd.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(
                    radius=2.5 * voxel_size,
                    max_nn=30
                )
            )

    distance_threshold = 5.0
    init = np.eye(4)

    transformations = []
    rmse_arr =[]
    # ---------------- ICP MODES ----------------

    if icp_method == 'point':
        reg = o3d.pipelines.registration.registration_icp(
            model_pcd,
            target_pcd,
            distance_threshold,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
        )

    elif icp_method == 'plane':
        ensure_normals(model_pcd)
        ensure_normals(target_pcd)

        reg = o3d.pipelines.registration.registration_icp(
            model_pcd,
            target_pcd,
            distance_threshold,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
        )

    elif icp_method == 'color':
        ensure_normals(model_pcd)
        ensure_normals(target_pcd)

        if not model_pcd.has_colors() or not target_pcd.has_colors():
            raise ValueError("Color ICP requires both point clouds to have colors.")

        reg = o3d.pipelines.registration.registration_colored_icp(
            model_pcd,
            target_pcd,
            voxel_size,              # max correspondence distance
            estimation_method=o3d.pipelines.registration.TransformationEstimationForColoredICP(
                lambda_geometric=0.968
            ),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=100
            )
        )

    else:
        raise ValueError(f"Unknown icp_method: {icp_method}")

    # Apply transform
    model_pcd.transform(reg.transformation)
    model_pcd.paint_uniform_color([1, 0, 0])
    transformations.append(reg.transformation)
    rmse_arr.append(reg.inlier_rmse)
    
    return transformations, model_pcd, rmse_arr

def getPartOffsetTranslation(part, isInt = False):
  part_adjustment_translation = [0, 0, 0]
  match part:
    case "top":
      part_adjustment_translation = 35 if isInt else [0, 5, 35]
    case "mid":
      part_adjustment_translation = -13 if isInt else [0, 3, -13]
    case "bot":
      part_adjustment_translation = -38 if isInt else [0, 0, -38]
  
  return part_adjustment_translation

def getPartOffsetTranslation_default(part, isInt = False):
  part_adjustment_translation = [0, 0, 0]
  match part:
    case "top":
      part_adjustment_translation = -13 if isInt else [0, 3, -13]
    case "mid":
      part_adjustment_translation = 35 if isInt else [0, 5, 35]
    case "bot":
      # part_adjustment_translation = -42 if isInt else [0, 0, -42]
      part_adjustment_translation = -42 if isInt else [0, 0, -42]
  
  return part_adjustment_translation

# def joint_icp_alignment(source_pcd, target_pcd, name_arr, initial_translate=None):
#   method = o3d.pipelines.registration.TransformationEstimationPointToPoint()
#   # Apply initial transformation if provided
#   color, part = name_arr
#   if initial_translate is not None:
#     current_center = source_pcd.get_center()
#     translation = initial_translate - current_center
#     source_pcd.translate(translation)
#   # source_pcd.paint_uniform_color([1, 0, 0])
#   # axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=40)
#   # all_items = [target_pcd, axis, source_pcd]
#   # o3d.visualization.draw_geometries(all_items)
#   # ICP registration
#   distance_threshold = 5  # Distance threshold
#   reg_p2p = o3d.pipelines.registration.registration_icp(
#     source_pcd, target_pcd, distance_threshold,
#     estimation_method=method,
#     criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
#   )
#   if initial_translate is not None:
#     T_init = np.eye(4)
#     T_init[:3, 3] = translation
#   else:
#     T_init = np.eye(4)

#   transforms = reg_p2p.transformation @ T_init
#   transforms_copy = copy.deepcopy(transforms)
#   source_pcd.transform(reg_p2p.transformation)

#   source_pcd.paint_uniform_color([1, 0, 0])
#   return transforms_copy, source_pcd, name_arr

def joint_icp_alignment(source_pcd, target_pcd, name_arr, initial_transform=None):
  method = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    
  # Default to identity if no init given
  if initial_transform is None:
    initial_transform = np.eye(4)
    
  # axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=40)
  # source_pcd_copy = copy.deepcopy(source_pcd)
  # source_pcd_copy.transform(initial_transform)
  # all_items = [target_pcd, axis, source_pcd_copy]
  # o3d.visualization.draw_geometries(all_items)

  distance_threshold = 5

  reg_p2p = o3d.pipelines.registration.registration_icp(
    source_pcd,
    target_pcd,
    distance_threshold,
    init=initial_transform,
    estimation_method=method,
    criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
      max_iteration=100
    )
  )

  # Apply final transform for visualization
  source_pcd_aligned = copy.deepcopy(source_pcd)
  source_pcd_aligned.transform(reg_p2p.transformation)
  source_pcd_aligned.paint_uniform_color([1, 0, 0])
  
  transform = copy.deepcopy(reg_p2p.transformation)
  return transform, source_pcd_aligned, name_arr

def getConstrainedTranformation(source_pcd: o3d.geometry.PointCloud,  target_pcd: o3d.geometry.PointCloud, color: str, part: str, icp_res):
  source_points = np.asarray(source_pcd.points)
  target_points = np.asarray(target_pcd.points)
  
  R, t = icp_res.transformation[:3, :3], icp_res.transformation[:3, 3]
  
  rotation_obj = Rotation.from_matrix(R)
  euler = rotation_obj.as_euler('xyz')  # Returns [rx, ry, rz] in radians
  match part:
    case ('top'):
      euler[1] = 0.0  # Y rotation locked
      euler[2] = 0.0  # z rotation locked
      R_locked = Rotation.from_euler('xyz', euler).as_matrix()
    case ('mid' | 'bot'):
      euler[0] = 0.0  # X rotation locked
      euler[2] = 0.0  # z rotation locked
      R_locked = Rotation.from_euler('xyz', euler).as_matrix()

  # Get correspondences
  corres = np.asarray(icp_res.correspondence_set)

  src_corr = source_points[corres[:, 0]]
  tgt_corr = target_points[corres[:, 1]]

  src_rotated = src_corr @ R_locked.T
  t_locked = np.mean(tgt_corr - src_rotated, axis=0)

  constrained_transform = np.eye(4)
  constrained_transform[:3, :3] = R_locked
  constrained_transform[:3, 3] = t_locked

  return constrained_transform


def recompute_translation(source_points, target_points, R_locked):
  # source_points, target_points are Nx3 numpy arrays (correspondences)
  src_rotated = source_points @ R_locked.T
  t_locked = np.mean(target_points - src_rotated, axis=0)
  return t_locked