import torch, detectron2, numpy as np, os, json, cv2, random, sys
import open3d as o3d
from cares_lib.vision.STagDetector import STagDetector
from collections import defaultdict

import utils.pixel_to_world as p2w
import utils.helper as helpers
import utils.alignment as alignment
import copy

from detectron2 import model_zoo
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.engine import DefaultPredictor, DefaultTrainer, DefaultTrainer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, DatasetCatalog, detection_utils, build_detection_train_loader
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import transforms as T

sys.path.insert(0, '/home/anyone/Documents/masters')
from cares_lib.vision.STagDetector import STagDetector
from realsense_camera_d400s.charuco_calibration import CharucoCalibrate as cc
from realsense_camera_d400s.camera_data import RealSenseCameraData as RS

FINGER_WHOLE_CONFIG_FILE = "/home/anyone/Documents/masters/object_detection/configs/fingers_whole/finger_whole_training_setup.json"
RBG_VAL_CONFIG_PATH = "/home/anyone/Documents/masters/object_detection/configs/fingers_whole/rgb_val.yaml"
# RBG_VAL_CONFIG_PATH = "/home/anyone/Documents/masters/object_detection/configs/tentacle/rgb_val.yaml"
FINGER_KEYPOINT_AXIS_VAL_CONFIG_PATH = "/home/anyone/Documents/masters/object_detection/configs/fingers_axis/rgb_val.yaml"
FINGER_KEYPOINT_CONFIG_FILE = "/home/anyone/Documents/masters/object_detection/configs/fingers_axis/finger_keypoint_axis_training_setup.json"

class RGBDPredictor:
  def __init__(self, cfg):
    self.cfg = cfg.clone()
    self.model = build_model(cfg)
    self.model.eval()
    DetectionCheckpointer(self.model).load(cfg.MODEL.WEIGHTS)

  def __call__(self, img):
    # Load RGBD .npy image (H, W, 4)
    assert img.dtype == np.float32
    H, W, _ = img.shape

    # Normalize
    image = (img - np.array(self.cfg.MODEL.PIXEL_MEAN, dtype=np.float32)) / np.array(self.cfg.MODEL.PIXEL_STD, dtype=np.float32)
    image = torch.tensor(image.transpose(2, 0, 1))  # (C, H, W)

    # Build inputs
    inputs = [{"image": image, "height": H, "width": W}]
    with torch.no_grad():
      outputs = self.model(inputs)
    return outputs

RVEC_KEY = 'rvec'
TVEC_KEY = 'tvec'
def GetAvgDeviceRvecTvecs(num_avg: int = 10):
  device_transforms = {}
  for _ in range(num_avg):
    frames = realsense_camera.get_frames()
    for serial, frame_obj in frames.items():
      color_image = frame_obj["color_image"]

      _, _, charuco_corners, charuco_corner_ids,  _ = CC.getCornersAndIds(color_image)

      camera_matrix = realsense_camera.devices[serial][realsense_camera.CAMERA_MATRIX_KEY]
      distortion_coeff = realsense_camera.devices[serial][realsense_camera.DISTORTION_COEFFS_KEY]
      rvec = np.empty(1)
      tvec = np.empty(1)
      _, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(charuco_corners, charuco_corner_ids, CC.BOARD, camera_matrix, distortion_coeff, rvec, tvec)

      device_info = {}
      if serial in device_transforms.keys():
        device_info = device_transforms[serial]
      device_info.setdefault("rvec_accum", []).append(rvec)
      device_info.setdefault("tvec_accum", []).append(tvec)
      device_transforms.setdefault(serial, device_info)

  for serial, data in device_transforms.items():
    rvec_avg = helpers.average_rvecs(data["rvec_accum"])
    tvec_avg = np.mean(np.stack(data["tvec_accum"], axis=0), axis=0)
    device_transforms[serial] = {
      RVEC_KEY: rvec_avg,
      TVEC_KEY: tvec_avg
    }

  return device_transforms

def getInstanceSegmentedPointCloud(detectron2_config, dataset_name, num_views:int = 1, alignment_correction_transforms:dict = None, bilat_smoothing: bool = False, median_filter: bool = False):
  device_transforms = GetAvgDeviceRvecTvecs()
  metadata = MetadataCatalog.get(dataset_name)
  class_names = metadata.thing_classes

  view_count = 0
  filtered_xyzrgb = []
  while view_count < num_views:
    device_masks = {}
    predictor = DefaultPredictor(detectron2_config)
    for serial, device in realsense_camera.devices.items():
      masks_data = {}
      detected_masks = []
      detected_classes = []
      depth_image = np.empty(1)
      outputs = None

      while (len(detected_masks) < 3):
        print((len(detected_masks)))
        all_frames = realsense_camera.get_frames()
        color_image = all_frames[serial]["color_image"]
        depth_image = all_frames[serial]["depth_image"]
        if bilat_smoothing:
          depth_float_bilat_smoothing = depth_image.astype(np.float32)
          depth_image = cv2.bilateralFilter(depth_float_bilat_smoothing, d=15, sigmaColor=5, sigmaSpace=80)
        if median_filter:
          depth_float_median_filter = depth_image.astype(np.float32)
          depth_image = cv2.medianBlur(depth_float_median_filter, 5)

        outputs = predictor(color_image)
        detected_masks = outputs["instances"].pred_masks.to("cpu").numpy().astype('uint8')
        detected_classes = outputs["instances"].pred_classes.to("cpu").numpy()

      masks_data["masks"] = detected_masks
      masks_data["classes"] = detected_classes
      masks_data["color_image"] = color_image
      masks_data["depth_image"] = depth_image
      device_masks[serial] = masks_data

    device_bitmasks = {}
    for serial, masks_obj in device_masks.items():
      color_bitmasks = defaultdict(list)
      for mask, class_id in zip(masks_obj["masks"], masks_obj["classes"]):
        color = class_names[class_id]
        color_bitmasks[color].append(mask)

        x, y = np.where(mask)
        coords = np.column_stack((y, x))

        depth = masks_obj["depth_image"][mask != 0]

        world_coords_seg = p2w.pixel_to_world(
          coords, depth,
          realsense_camera.devices[serial][realsense_camera.CAMERA_MATRIX_KEY],
          device_transforms[serial][RVEC_KEY],
          device_transforms[serial][TVEC_KEY],
        )

        if alignment_correction_transforms and serial in alignment_correction_transforms.keys():
          transform = alignment_correction_transforms[serial]
          R = transform[:3, :3]  # 3x3 rotation
          t = transform[:3, 3]   # translation vector
          world_coords_seg = world_coords_seg @ R.T + t

        rgb = masks_obj["color_image"][mask != 0][:, [2, 1, 0]] / 255.0
        xyzrgb = np.column_stack((world_coords_seg, rgb))
        filtered_xyzrgb.append(xyzrgb)
      device_bitmasks[serial] = {
        cls: np.bitwise_or.reduce(masks, axis=0)
        for cls, masks in color_bitmasks.items()
      }
    view_count += 1
    print(f"capture {view_count}")
    # input("Press Enter to continue...")
  filtered_xyzrgb = np.vstack(filtered_xyzrgb)
  filtered_xyzrgb = helpers.FilterDistance(filtered_xyzrgb, [280, 350, 0])

  xyz_points, rgb_colors = np.split(filtered_xyzrgb, [3], axis=1)

  return xyz_points, rgb_colors, device_bitmasks

def makeCharucoGridPointCloud(grid_resolution):
  grid_xyz = np.empty((0, 3), dtype=np.float32)
  grid_rgb = np.empty((0, 3), dtype=np.float32)
  x_vals = np.linspace(0, CC.SQUARES_VERTICALLY * CC.SQUARE_LENGTH, grid_resolution)
  y_vals = np.linspace(0, CC.SQUARES_HORIZONTALLY * CC.SQUARE_LENGTH, grid_resolution)
  for y in y_vals:
    for x in x_vals:
      grid_xyz = np.vstack((grid_xyz, [x, y, 0.0]))
      if x == 0 and y == 0:
        grid_rgb = np.vstack((grid_rgb, [0, 1, 0]))
      else:
        grid_rgb = np.vstack((grid_rgb, [1, 0, 0]))
  grid_pcd = o3d.geometry.PointCloud()
  grid_pcd.points = o3d.utility.Vector3dVector(grid_xyz)
  grid_pcd.colors = o3d.utility.Vector3dVector(grid_rgb)

  return grid_pcd

def getJointAxisKeypoints(cfg, frame, dataset_name, realsense_camera, cam_serial, axis_dim, device_trans):
  color_image = frame["color_image"]
  depth_image = frame["depth_image"]
  camera_matrix = realsense_camera.devices[cam_serial][realsense_camera.CAMERA_MATRIX_KEY]
  rvec = device_trans[cam_serial][RVEC_KEY]
  tvec = device_trans[cam_serial][TVEC_KEY]

  predictor = DefaultPredictor(cfg)
  outputs = predictor(color_image)
  height, width = outputs["instances"].image_size

  # Instances object
  instances = outputs["instances"]
  num_instances = len(instances)
  if num_instances <= 0: return 0
  pred_classes = instances.pred_classes.cpu().numpy()     # class IDs
  pred_keypoints = instances.pred_keypoints.cpu().numpy() # shape: (N, K, 3)

  # Metadata
  metadata = MetadataCatalog.get(dataset_name)
  class_names = metadata.thing_classes
  keypoint_names = metadata.keypoint_names

  parts = defaultdict(list)
  parts_list = []
  # Loop through detections
  for i, class_id in enumerate(pred_classes):
    class_name = class_names[class_id]
    keypoints = pred_keypoints[i]  # shape (K, 3)

    part_data = {}
    pixel_points = []
    obj_points = []
    realworld_keypoints = {}
    center_pixel_coord = []
    for j, (x, y, score) in enumerate(keypoints):
      kp_name = keypoint_names[j]

      x, y = int(x), int(y)
      pixel_points.append([x, y])
      obj_points.append(axis_dim[kp_name])

      world_coords = p2w.pixel_to_world(
        [[x, y]], [depth_image[y][x]],
        camera_matrix,
        rvec,
        tvec,
      )
      realworld_keypoints[kp_name] = world_coords
      center_pixel_coord = [x, y]
    # calc rotation:
    # success, part_rvec, part_tvec = cv2.solvePnP(
    #   np.array(obj_points, dtype=np.float32),
    #   np.array(pixel_points, dtype=np.float32),
    #   camera_matrix,
    #   None,
    #   flags=cv2.SOLVEPNP_P3P
    # )
    # print(f"{part_rvec}, {part_tvec}")

    # projected_points, _ = cv2.projectPoints(
    #   np.array(obj_points, dtype=np.float32), part_rvec, part_tvec, camera_matrix, None
    # )

    # # Compute reprojection error
    # error = np.mean(np.linalg.norm(pixel_points - projected_points.squeeze(), axis=1))
    # # print(f"{class_name} Reprojection error:", error)

    # rotation_matrix, _ = cv2.Rodrigues(part_rvec)

    part_data["keypoints"] = realworld_keypoints
    part_data["center_pixel_coord"] = center_pixel_coord
    # part_data["rotation"] = rotation_matrix
    # part_data["pnp_reprojection_err"] = error
    part_data["name"] =  class_name
    parts[class_name].append(part_data)
    parts_list.append(part_data)

  detected_axis = defaultdict(
    lambda: defaultdict(list)
  )
  for part_name, part_data_list in parts.items():
    for part_data in part_data_list:
      side = "right"
      if part_data["center_pixel_coord"][0] < width//2: side = "left"
      detected_axis[side][part_name].append(part_data)

  return detected_axis, num_instances, parts_list

class KeypointVisualizer(Visualizer):
  def draw_instance_predictions(self, predictions, kp_names, kp_colors):
    vis_output = super().draw_instance_predictions(predictions)

    if predictions.has("pred_keypoints"):
      keypoints = predictions.pred_keypoints.cpu().numpy()
      for instance_keypoints in keypoints:
        for idx, (x, y, prob) in enumerate(instance_keypoints):
          name = kp_names[idx]
          color = tuple(kp_colors[name])
          self.draw_circle((x, y), radius=4, color=color)
    return vis_output

def getDevicePointclouds(realsense_obj, device_transforms):
  device_pcds = {}
  voxel_size=0.5
  frames = realsense_obj.get_frames()
  for serial, frame_obj in frames.items():
    color_image = frame_obj["color_image"]
    depth_image = frame_obj["depth_image"]

    h, w = depth_image.shape
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    depth = depth_image.flatten()

    # Filter out invalid depth (e.g., 0)
    valid = depth > 0
    xx = xx.flatten()[valid]
    yy = yy.flatten()[valid]
    depth = depth[valid]

    pixel_coords = np.stack([xx, yy], axis=1)
    world_coords_curr = p2w.pixel_to_world(
      pixel_coords, depth,
      realsense_camera.devices[serial][realsense_camera.CAMERA_MATRIX_KEY],
      device_transforms[serial][RVEC_KEY],
      device_transforms[serial][TVEC_KEY],
    )
    colors_curr = color_image[yy, xx][:, [2, 1, 0]].astype(np.float32) / 255.0

    xyzrgb = np.column_stack((world_coords_curr, colors_curr))
    world_coords = helpers.FilterDistance(xyzrgb, [280, 350, 0])

    world_coords, colors = np.split(world_coords, [3], axis=1)
    world_coords = np.vstack(world_coords)
    colors = np.vstack(colors)

    curr_pcd = o3d.geometry.PointCloud()
    curr_pcd.points = o3d.utility.Vector3dVector(world_coords)
    curr_pcd.colors = o3d.utility.Vector3dVector(colors)

    pcd_down = curr_pcd.voxel_down_sample(voxel_size)

    device_pcds[serial]= pcd_down
  return device_pcds

# frames formate:
# {
#   id: [color_np_array_image, depth_np_array_image]
#   ... 
# }
def getDeviceAlignmentTransformation(realsense_obj, device_transforms, with_color_icp:bool = False) -> dict:
  device_pcds = getDevicePointclouds(realsense_obj, device_transforms)
  print(f"device_pcds: {device_pcds}")

  voxel_size=0.5
  count = 0
  transforms = defaultdict()
  target_pcd = None
  cumulative_target = copy.deepcopy(target_pcd)
  cumulative_target_with_color_icp = copy.deepcopy(target_pcd)
  for serial, source_pcd in device_pcds.items():
    print(f"count: {count}")
    if count == 0:
      target_pcd = cumulative_target = cumulative_target_with_color_icp = source_pcd
      count += 1
      continue

    icp_res = o3d.pipelines.registration.registration_icp(
      source_pcd, cumulative_target, 7,
      estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
      criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80)
    )
    transformed_source_pcd = copy.deepcopy(source_pcd)
    transformed_source_pcd.transform(icp_res.transformation)
    cumulative_target += transformed_source_pcd

    cumulative_target_with_normals = copy.deepcopy(cumulative_target_with_color_icp)
    cumulative_target_with_normals.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    transformed_source_pcd_with_normals = copy.deepcopy(transformed_source_pcd)
    transformed_source_pcd_with_normals.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))

    transforms[serial] = icp_res.transformation

    if with_color_icp:
      # Colored ICP is better if you have RGB
      color_icp_res = o3d.pipelines.registration.registration_colored_icp(
        transformed_source_pcd_with_normals, cumulative_target_with_normals,
        max_correspondence_distance=voxel_size,   # use voxel_size here
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
          relative_fitness=1e-5,
          relative_rmse=1e-5,
          max_iteration=50
        )
      )
      transformed_source_pcd.transform(color_icp_res.transformation)
      cumulative_target_with_color_icp += transformed_source_pcd

      transforms[serial] = color_icp_res.transformation

    count += 1

  return transforms

realsense_camera = RS()
realsense_camera.start_all_pipelines()

options = [
  "Run on saved images",
  "Run with realsense camera",
  "Run using charuco plotting + icp fitting",
  "Plot entire image",
  "plot charuco section all",
  "test color icp",
  "pointcloud smoothing",
  "rgbd filter testing",
  "model fitting with filters",
  "transform using axis detection",
  "test icp on captured pointclouds",
  "icp comparison: point, plane, color",
  "test joint segments relative to its own finger's base",
  "show colored multi-finger finger models",
  "hard code pos vs keypoint init"
]
display_message = "Select process to run:\n"
for index, option in enumerate(options):
  display_message += f"[{index+1}] " + option + '\n'
print(display_message)
num = 1
try:
  num = int(input(f"Enter option (1-{len(options)}): "))
  if not (num > 0 and num <= len(options)):
    print('error: only listed values will be accepted')
except ValueError:
  print('invalid input')

match num:
  case 1:
    # Instance seg detectron2 congig
    whole_finger_seg_config = get_cfg()
    whole_finger_seg_config.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    whole_finger_seg_config.merge_from_file(RBG_VAL_CONFIG_PATH)
    whole_finger_seg_custom_metadata = MetadataCatalog.get("multi_finger")
    MetadataCatalog.get("multi_finger").thing_classes = ["Blue", "Gray", "Red", "Yellow"]
    is_depth = len(whole_finger_seg_config.MODEL.PIXEL_MEAN) == 4

    TEST_IMAGES_PATH = "/home/anyone/Documents/masters/object_detection/images/val/test/rgb"
    NUM_VIS = 10

    dir_obj = os.listdir(TEST_IMAGES_PATH)
    for img_name in random.sample(dir_obj, NUM_VIS):
      img_path = os.path.join(TEST_IMAGES_PATH, img_name)
      img = None
      if not os.path.isfile(img_path):
        continue
      try:
        img = np.load(img_path).astype("float32")
      except:
        img = cv2.imread(img_path)
      
      print(is_depth)
      predictor = RGBDPredictor(whole_finger_seg_config) if is_depth else DefaultPredictor(whole_finger_seg_config)
      outputs = predictor(img)
      v = Visualizer(img[:, :, ::-1], scale=1, instance_mode=ColorMode.IMAGE_BW)
      out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
      cv2.imshow("results", out.get_image()[:, :, ::-1])
      cv2.waitKey(0)
  case 2:
    def run_inference(image, transform, model):
      height, width = image.shape[:2]
      image = transform.get_transform(image).apply_image(image)
      image = image.astype("float32").transpose(2, 0, 1)
      inputs = {"image": torch.as_tensor(image).cuda(), "height": height, "width": width}
      with torch.no_grad():
        return model([inputs])[0]

    # Instance seg detectron2 congig
    whole_finger_training_config = {}
    with open(FINGER_WHOLE_CONFIG_FILE) as json_file:
      whole_finger_training_config = json.load(json_file)

    dataset_names = []
    merged_name = ""
    for dataset in whole_finger_training_config["datasets"]:
      dataset_names.append(dataset["name"])
    merged_name = "+".join(dataset_names)

    whole_finger_seg_cfg = get_cfg()
    whole_finger_seg_cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    whole_finger_seg_cfg.merge_from_file(RBG_VAL_CONFIG_PATH)
    whole_finger_seg_custom_metadata = MetadataCatalog.get(merged_name)
    MetadataCatalog.get(merged_name).thing_classes = ["Blue"]

    whole_finger_seg_model = build_model(whole_finger_seg_cfg)
    whole_finger_seg_model.eval()
    DetectionCheckpointer(whole_finger_seg_model).load(whole_finger_seg_cfg.MODEL.WEIGHTS)
    seg_transform = T.ResizeShortestEdge(
      [whole_finger_seg_cfg.INPUT.MIN_SIZE_TEST, whole_finger_seg_cfg.INPUT.MIN_SIZE_TEST],
      whole_finger_seg_cfg.INPUT.MAX_SIZE_TEST
    )

    # keypoint axis detectron2 config
    keypoint_training_config = {}
    with open(FINGER_KEYPOINT_CONFIG_FILE) as json_file:
      keypoint_training_config = json.load(json_file)

    dataset_names = []
    merged_name = ""
    for dataset in keypoint_training_config["datasets"]:
      dataset_names.append(dataset["name"])
    merged_name = "+".join(dataset_names)

    keypoints_cfg = get_cfg()
    keypoints_cfg.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
    keypoints_cfg.merge_from_file(FINGER_KEYPOINT_AXIS_VAL_CONFIG_PATH)
    keypoints_custom_metadata = MetadataCatalog.get(merged_name)
    MetadataCatalog.get(merged_name).keypoint_names = keypoint_training_config["keypoint_names"]
    MetadataCatalog.get(merged_name).keypoint_flip_map = [tuple(keypoint_training_config["keypoint_flip_map"])]
    MetadataCatalog.get(merged_name).thing_classes = keypoint_training_config["thing_classes"]

    axis_keypoint_model = build_model(keypoints_cfg)
    axis_keypoint_model.eval()
    DetectionCheckpointer(axis_keypoint_model).load(keypoints_cfg.MODEL.WEIGHTS)
    keypoint_transform = T.ResizeShortestEdge(
      [keypoints_cfg.INPUT.MIN_SIZE_TEST, keypoints_cfg.INPUT.MIN_SIZE_TEST],
      keypoints_cfg.INPUT.MAX_SIZE_TEST
    )

    is_depth = len(whole_finger_seg_cfg.MODEL.PIXEL_MEAN) == 4

    while True:
      if cv2.waitKey(1) & 0xFF == ord('q'):
        realsense_camera.stop_all_pipelines()
        cv2.destroyAllWindows()
        break
      
      # color_image, depth_image = realsense_camera.get_frame()

      all_frames = realsense_camera.get_frames()
      for serial, frame in all_frames.items():
        color_image = frame["color_image"]
        depth_image = frame["depth_image"]

        # image for visualisation
        vis_img = color_image.copy()

        # segmentation outputs
        seg_outputs = run_inference(color_image, seg_transform, whole_finger_seg_model)
        seg_instances = seg_outputs["instances"].to("cpu")
        seg_boxes = seg_instances.pred_boxes.tensor.numpy()
        seg_scores = seg_instances.scores.numpy()
        seg_classes = seg_instances.pred_classes.numpy()
        seg_masks = seg_instances.pred_masks.numpy() if seg_instances.has("pred_masks") else None

        for i in range(len(seg_instances)):
          color = tuple(np.random.randint(0, 255, 3).tolist())

          # draw mask
          if seg_masks is not None:
            mask = seg_masks[i]
            vis_img[mask] = (0.6 * np.array(color) + 0.4 * vis_img[mask]).astype(np.uint8)

          # draw bbox
          x1, y1, x2, y2 = seg_boxes[i].astype(int)
          cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)

          # label with class + score
          class_names = whole_finger_seg_custom_metadata.thing_classes
          label = f"{class_names[seg_classes[i]]}: {seg_scores[i]:.2f}"
          cv2.putText(vis_img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # segmentation outputs
        if serial in ["211422061480", "211422062075"]:
          keypoint_outputs = run_inference(color_image, keypoint_transform, axis_keypoint_model)
          keypoint_instances = keypoint_outputs["instances"].to("cpu")
          keypoint_classes = keypoint_instances.pred_classes.numpy()
          keypoint_points = keypoint_instances.pred_keypoints.numpy() if keypoint_instances.has("pred_keypoints") else None

          for person_kpts in keypoint_points:     # loop over each detected person
            for x, y, prob in person_kpts:
              cv2.circle(vis_img, (int(x), int(y)), 3, (0, 255, 0), -1)

        # show visualised image
        cv2.imshow(f"camera {serial}", vis_img)

  case 3:
    # Instance seg detectron2 congig
    whole_finger_seg_config = get_cfg()
    whole_finger_seg_config.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    whole_finger_seg_config.merge_from_file(RBG_VAL_CONFIG_PATH)
    whole_finger_seg_custom_metadata = MetadataCatalog.get("multi_finger")
    MetadataCatalog.get("multi_finger").thing_classes = ["Blue", "Gray", "Red", "Yellow"]
    is_depth = len(whole_finger_seg_config.MODEL.PIXEL_MEAN) == 4

    # saved_calibration_data = None
    # with open("/home/anyone/Documents/masters/calibration_data_factory.json") as f:
    #   saved_calibration_data = json.load(f)
    # camera_matrix = np.array(saved_calibration_data['color']["camera_matrix"])
    # distortion_coeff = np.array(saved_calibration_data['color']["dist_coeffs"])

    # CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20)
    CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)

    # stag vars
    stageDetector = STagDetector(40, 11)
    fontFace = cv2.FONT_HERSHEY_SIMPLEX
    fontScale = 0.3
    thickness = 1
    lineType = cv2.LINE_AA
    detected_color = (0, 0, 225)

    # calc rvec tvec for devices
    device_transforms = {}
    frames = realsense_camera.get_frames()
    for serial, frame_obj in frames.items():
      color_image = frame_obj["color_image"]
      depth_image = frame_obj["depth_image"]


      marker_corners, marker_ids, charuco_corners, charuco_corner_ids,  marked_img = CC.getCornersAndIds(color_image)

      camera_matrix = realsense_camera.devices[serial][realsense_camera.CAMERA_MATRIX_KEY]
      distortion_coeff = realsense_camera.devices[serial][realsense_camera.DISTORTION_COEFFS_KEY]
      rvec = np.empty(1)
      tvec = np.empty(1)
      _, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(charuco_corners, charuco_corner_ids, CC.BOARD, camera_matrix, distortion_coeff, rvec, tvec)
      cv2.drawFrameAxes(marked_img, camera_matrix, distortion_coeff, rvec, tvec, 20)

      device_info = {}
      device_info['rvec'] = rvec
      device_info['tvec'] = tvec
      device_info['camera_matrix'] = camera_matrix
      device_info['dist_coeffs'] = distortion_coeff
      device_transforms[serial] = device_info

    view_count = 0
    NUM_VIEWS = 1
    filtered_xyzrgb = []
    while view_count < NUM_VIEWS:
      device_masks = {}
      predictor = RGBDPredictor(whole_finger_seg_config) if is_depth else DefaultPredictor(whole_finger_seg_config)
      for serial, device in realsense_camera.devices.items():
        masks_data = {}
        detected_masks = []
        depth_image = np.empty(1)
        outputs = None
        while (len(detected_masks) < 2):
          print((len(detected_masks)))
          all_frames = realsense_camera.get_frames()
          color_image = all_frames[serial]["color_image"]
          depth_image = all_frames[serial]["depth_image"]

          outputs = predictor(color_image)
          detected_masks = outputs["instances"].pred_masks.to("cpu").numpy().astype('uint8')
        
        v = Visualizer(color_image[:, :, ::-1], scale=1, instance_mode=ColorMode.IMAGE_BW, metadata=whole_finger_seg_custom_metadata)
        out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
        # cv2.imshow(f"camera {serial}", out.get_image()[:, :, ::-1])
        # cv2.waitKey(0)

        masks_data["masks"] = detected_masks
        masks_data["color_image"] = color_image
        masks_data["depth_image"] = depth_image
        device_masks[serial] = masks_data

      for serial, masks_obj in device_masks.items():

        # corners, ids = stageDetector.test(masks_obj["color_image"])
        # for j in range(len(corners)):
        #   coord = helpers.line_intersection((corners[j][0][0], corners[j][0][2]), (corners[j][0][1], corners[j][0][3]))
        #   color_image = cv2.circle(masks_obj["color_image"], tuple(coord), 5, detected_color, 2)
        #   # cv2.putText(masks_obj["color_image"], f"ID{ids[j]} Detected", tuple(coord), fontFace, fontScale, detected_color, thickness, lineType)

        #   if ids[j] == 2:
        #     depth = depth_image[coord[1], coord[0]]
        #     # flip coords
        #     stag_world_custom = p2w.pixel_to_world(coord[0], coord[1], depth, camera_matrix, device_transforms[serial]["rvec"], device_transforms[serial]["tvec"])
        #     cv2.putText(masks_obj["color_image"], f"coord: {stag_world_custom}", tuple(coord), fontFace, fontScale, detected_color, thickness, lineType)
        #     print(stag_world_custom)
        
        #   cv2.imshow(f"cam {serial}", masks_obj["color_image"])
        # cv2.waitKey(0)
        
        for mask in masks_obj["masks"]:
          contour, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
          contour = np.array(contour[0].reshape(-1, 2))
          x, y = np.where(mask)
          coords = np.column_stack((y, x))

          depth = masks_obj["depth_image"][mask != 0]
          
          world_coords_seg = p2w.pixel_to_world(
            coords, depth,
            device_transforms[serial]['camera_matrix'],
            device_transforms[serial]['rvec'],
            device_transforms[serial]['tvec'],
          )

          rgb = masks_obj["color_image"][mask != 0][:, [2, 1, 0]] / 255.0
          xyzrgb = np.column_stack((world_coords_seg, rgb))
          # xyzrgb = helpers.Filter3DOutlier(xyzrgb)
          # xyzrgb = helpers.FilterDistance(xyzrgb, 3000)
          # print("xyzrgb after", xyzrgb.shape)
          filtered_xyzrgb.append(xyzrgb)

      view_count += 1
      input("Press Enter to continue...")
  
      # fig = plt.figure()
      # ax = fig.add_subplot(projection='3d')

      # filtered_xyzrgb = helpers.Filter3DOutlier(filtered_xyzrgb, 3)
      # print("point data after:", filtered_xyzrgb.shape)
    # world_coords = helpers.FilterDistance(filtered_xyzrgb)
    filtered_xyzrgb = np.vstack(filtered_xyzrgb)
    filtered_xyzrgb = helpers.FilterDistance(filtered_xyzrgb)
    # # The list [1, 2, 3] means:
    # #   split before column 1 (→ a)
    # #   split before column 2 (→ b)
    # #   split before column 3 (→ c)
    # #   the rest (→ d)
    # print(filtered_xyzrgb)
    # xw, yw, zw, color = np.split(np.array(filtered_xyzrgb), [1, 2, 3], axis=1)
    xyz_points, rgb_colors = np.split(filtered_xyzrgb, [3], axis=1)
    print(rgb_colors.shape)
    
    print("xyz:", xyz_points.shape, "rgb:", rgb_colors.shape)

    grid_res = 50
    x_vals = np.linspace(0, CC.SQUARES_VERTICALLY * CC.SQUARE_LENGTH, grid_res)
    y_vals = np.linspace(0, CC.SQUARES_HORIZONTALLY * CC.SQUARE_LENGTH, grid_res)
    for y in y_vals:
      for x in x_vals:
        xyz_points = np.vstack((xyz_points, [x, y, 0.0]))
        if x == 0 and y == 0:
          rgb_colors = np.vstack((rgb_colors, [0, 1, 0]))
        else:
          rgb_colors = np.vstack((rgb_colors, [1, 0, 0]))
        

    # rgb_colors = cv2.cvtColor(rgb_colors.astype(np.uint8), cv2.COLOR_BGR2RGB)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz_points)
    pcd.colors = o3d.utility.Vector3dVector(rgb_colors)
    pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.0)
    pcd.voxel_down_sample(voxel_size = 1)
    pcd.estimate_normals(
      search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=2, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(k=15)

    models = alignment.GetFingerModelsFromDir("/home/anyone/Documents/masters/object_detection/3d_models/finger/fingers_ply")
    # ===============================================================================================================================
    initialised_models = []
    unaligned_models = []
    aligned_models = []
    model_point_clouds = []
    origin = [0, 0, 0]
    color_count = 0
    for colorstr, color_meshs in models.items():
      for partstr, part in color_meshs.items():
        mesh, path = part
        transform = np.eye(4)
        match colorstr:
          case 'blue':
            R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
            mesh.rotate(R, center=origin)
            transform  = alignment.create_transformation_matrix(
              translation=[150, 100, -40]
            )
          case 'yellow':
            R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
            mesh.rotate(R, center=origin)
            transform  = alignment.create_transformation_matrix(
              translation=[150, 280, -40]
            )
          case 'gray':
            transform  = alignment.create_transformation_matrix(
              translation=[60, 180, -40]
            )
          case 'red':
            transform  = alignment.create_transformation_matrix(
              translation=[240, 200, -40]
            )
        mesh.transform(transform)
        mesh.paint_uniform_color([0, 1, 0])
        unaligned_models.append(mesh)
        transformations, model_pcd = alignment.align_model_to_pointcloud_icp(mesh, pcd)
        # res = alignment.run_color_icp(model_pcd, pcd)
        model_point_clouds.append(model_pcd)
        # model_pcd.voxel_down_sample(voxel_size = 0.0005)
        # model_pcd.estimate_normals(
        #   search_param=o3d.geometry.KDTreeSearchParamHybrid(
        #     radius=0.05,  # neighborhood size for normal calculation
        #     max_nn=30     # max nearest neighbors
        #   )
        # )

        # constrained_transform = alignment.getConstrainedTranformation(model_pcd, pcd, colorstr, partstr, result)
        aligned_model = copy.deepcopy(mesh)
        for transform in transformations:
          aligned_model = aligned_model.transform(transform)
        aligned_model.paint_uniform_color([1, 0, 0])
        aligned_models.append(aligned_model)

      color_count += 1

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
    others = [pcd, axis]
    
    all_objects = aligned_models + unaligned_models + others
    # all_objects = others
    o3d.visualization.draw_geometries(all_objects)

  case 4:
    # CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20)
    # CC = cc(ARUCO_DICT=cv2.aruco.DICT_4X4_50, SQUARE_LENGTH=65, MARKER_LENGTH=48, SQUARES_VERTICALLY=6, SQUARES_HORIZONTALLY=4)
    CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)
    world_coords = np.empty((0, 3), dtype=np.float32)
    colors = np.empty((0, 3), dtype=np.float32)
    # while True:
    frames = realsense_camera.get_frames()
    str = ''
    for serial, frame_obj in frames.items():
      color_image = frame_obj["color_image"]
      depth_image = frame_obj["depth_image"]
      

      marker_corners, marker_ids, charuco_corners, charuco_corner_ids,  marked_img = CC.getCornersAndIds(color_image)

      camera_matrix = realsense_camera.devices[serial][realsense_camera.CAMERA_MATRIX_KEY]
      distortion_coeff = realsense_camera.devices[serial][realsense_camera.DISTORTION_COEFFS_KEY]
      print(f"cam {serial}: camera_matrix: {camera_matrix}")
      print(f"cam {serial}: distortion_coeff: {distortion_coeff}")
      rvec = np.empty(1)
      tvec = np.empty(1)
      # while (rvec)
      _, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(charuco_corners, charuco_corner_ids, CC.BOARD, camera_matrix, distortion_coeff, rvec, tvec)
      print(rvec, tvec)

      h, w = depth_image.shape
      xx, yy = np.meshgrid(np.arange(w), np.arange(h))
      depth = depth_image.flatten()

      # Filter out invalid depth (e.g., 0)
      valid = depth > 0
      xx = xx.flatten()[valid]
      yy = yy.flatten()[valid]
      depth = depth[valid]

      pixel_coords = np.stack([xx, yy], axis=1)
      world_coords_curr = p2w.pixel_to_world(pixel_coords, depth, camera_matrix, rvec, tvec)

      world_coords = np.vstack([world_coords, world_coords_curr])
      colors_curr = color_image[yy, xx][:, [2, 1, 0]].astype(np.float32) / 255.0
      colors = np.vstack([colors, colors_curr])

    cv2.waitKey(0)

    # grid_res = 50
    # x_vals = np.linspace(0, CC.SQUARES_VERTICALLY * CC.SQUARE_LENGTH, grid_res)
    # y_vals = np.linspace(0, CC.SQUARES_HORIZONTALLY * CC.SQUARE_LENGTH, grid_res)
    # for y in y_vals:
    #   for x in x_vals:
    #     # xyz_points.append([x, y, 0.0])  # Z = 0 means on the board plane
    #     world_coords = np.vstack((world_coords, [x, y, 0.0]))
    #     if x == 0 and y == 0:
    #       # rgb_colors.append([0, 1, 0])  # green corner
    #       colors = np.vstack((colors, [0, 1, 0]))
    #     else:
    #       # rgb_colors.append([1, 0, 0])  # red
    #       colors = np.vstack((colors, [1, 0, 0]))

    world_coords = np.column_stack((world_coords, colors))
    world_coords = helpers.FilterDistance(world_coords)
    
    world_coords, colors = np.split(world_coords, [3], axis=1)
    world_coords = np.vstack(world_coords)
    colors = np.vstack(colors)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(world_coords)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([pcd])

  case 5:
    CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)
    # CC = cc(ARUCO_DICT=cv2.aruco.DICT_4X4_50, SQUARE_LENGTH=65, MARKER_LENGTH=48, SQUARES_VERTICALLY=6, SQUARES_HORIZONTALLY=4)

    AVERAGING_LOOP_NUM = 10

    # calc rvec tvec for devices
    device_transforms = {}
    
    for i in range(AVERAGING_LOOP_NUM):
      frames = realsense_camera.get_frames()
      for serial, frame_obj in frames.items():
        color_image = frame_obj["color_image"]
        depth_image = frame_obj["depth_image"]

        marker_corners, marker_ids, charuco_corners, charuco_corner_ids,  marked_img = CC.getCornersAndIds(color_image)

        camera_matrix = realsense_camera.devices[serial][realsense_camera.CAMERA_MATRIX_KEY]
        distortion_coeff = realsense_camera.devices[serial][realsense_camera.DISTORTION_COEFFS_KEY]
        rvec = np.empty(1)
        tvec = np.empty(1)
        _, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(charuco_corners, charuco_corner_ids, CC.BOARD, camera_matrix, distortion_coeff, rvec, tvec)
        # cv2.drawFrameAxes(color_image, camera_matrix, distortion_coeff, rvec, tvec, 20)
        # cv2.imshow(f"cam {serial}", color_image)

        device_info = {}
        if serial in device_transforms.keys():
          device_info = device_transforms[serial]
        device_info.setdefault("rvec_accum", []).append(rvec)
        device_info.setdefault("tvec_accum", []).append(tvec)

        device_transforms.setdefault(serial, device_info)
        # print(f"cam {serial}: {rvec.T}")
      
      # cv2.waitKey(0)

    for serial, data in device_transforms.items():
      # Use a robust average function
      rvec_avg = helpers.average_rvecs(data["rvec_accum"])  # You must implement this!
      tvec_avg = np.mean(np.stack(data["tvec_accum"], axis=0), axis=0)
      # print(f"cam {serial} all rvecs: {device_transforms[serial]['rvec_accum']}")
      # print(f"cam {serial} all tvecs: {device_transforms[serial]['tvec_accum']}")

      device_transforms[serial] = {
        "rvec": rvec_avg,
        "tvec": tvec_avg
      }
      # print(f"cam {serial} rvec_avg: {rvec_avg}")
      # print(f"cam {serial} tvec_avg: {tvec_avg}")
    
    world_coords = np.empty((0, 3), dtype=np.float32)
    colors = np.empty((0, 3), dtype=np.float32)
    frames = realsense_camera.get_frames()
    for serial, frame_obj in frames.items():
      color_image = frame_obj["color_image"]
      depth_image = frame_obj["depth_image"]

      # cv2.drawFrameAxes(color_image, camera_matrix, distortion_coeff, device_transforms[serial]["rvec"], device_transforms[serial]["tvec"], 20)
      # cv2.imshow(f"cam {serial}", color_image)

      h, w = depth_image.shape
      xx, yy = np.meshgrid(np.arange(w), np.arange(h))
      
      depth_float_bilat_smoothing = depth_image.astype(np.float32)
      depth_bilat = cv2.bilateralFilter(depth_float_bilat_smoothing, d=15, sigmaColor=5, sigmaSpace=80)
      depth_bilat = depth_bilat.flatten()
      
      depth_float_median_filter = depth_image.astype(np.float32)
      depth_median = cv2.medianBlur(depth_float_median_filter, 5)
      depth_median = depth_median.flatten()
      
      depth_maps = [depth_image, depth_bilat, depth_median]
      
      for depth in depth_maps:
        # Filter out invalid depth (e.g., 0)
        valid = depth > 0
        xx = xx.flatten()[valid]
        yy = yy.flatten()[valid]
        depth = depth[valid]

        pixel_coords = np.stack([xx, yy], axis=1)
        world_coords_curr = p2w.pixel_to_world(pixel_coords, depth, camera_matrix, device_transforms[serial]["rvec"], device_transforms[serial]["tvec"])

        world_coords = np.vstack([world_coords, world_coords_curr])
        colors_curr = color_image[yy, xx].astype(np.float32) / 255.0
        colors = np.vstack([colors, colors_curr])

    xyzrgb = np.column_stack((world_coords, colors))
    world_coords = helpers.FilterDistance(xyzrgb)

    world_coords, colors = np.split(world_coords, [3], axis=1)
    world_coords = np.vstack(world_coords)
    colors = np.vstack(colors)

    grid_res = 50
    x_vals = np.linspace(0, CC.SQUARES_VERTICALLY * CC.SQUARE_LENGTH, grid_res)
    y_vals = np.linspace(0, CC.SQUARES_HORIZONTALLY * CC.SQUARE_LENGTH, grid_res)
    for y in y_vals:
      for x in x_vals:
        world_coords = np.vstack((world_coords, [x, y, 0.0]))
        if x == 0 and y == 0:
          colors = np.vstack((colors, [0, 1, 0]))
        else:
          colors = np.vstack((colors, [1, 0, 0]))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(world_coords)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # model_path = "/home/anyone/Documents/masters/object_detection/3d_models/realsense_box.stl"
    # model_mesh = o3d.io.read_triangle_mesh(model_path)

    # # R = model_mesh.get_rotation_matrix_from_xyz((np.pi/2, np.pi/4, np.pi/4))
    # R = model_mesh.get_rotation_matrix_from_xyz((-1*np.pi/2, np.pi/2, np.pi/4))
    # model_mesh
    # model_mesh.rotate(R, center=(0, 0, 0))
    # model_mesh.translate((240, 270, -50))
    # model_mesh.paint_uniform_color([0, 1, 0])

    # # Align model to point cloud
    # transformation, fitness, rmse = helpers.align_model_to_pointcloud_icp(model_mesh, pcd)
    
    # # Apply transformation to model
    # aligned_model = copy.deepcopy(model_mesh)
    # aligned_model = aligned_model.transform(transformation)
    # aligned_model.paint_uniform_color([1, 0, 0])

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
    # o3d.visualization.draw_geometries([model_mesh, aligned_model, pcd, axis])
    o3d.visualization.draw_geometries([pcd, axis])

  case 6:
    box_mesh = o3d.io.read_triangle_mesh("/home/anyone/Documents/masters/object_detection/3d_models/realsense_box.stl")

    origin = [0, 0, 0]
    gap = 50
    vert_gap = 60
    num_points = 20000
    
    red_box_1 = copy.deepcopy(box_mesh)
    red_box_1.paint_uniform_color([1, 0, 0])
    R = red_box_1.get_rotation_matrix_from_xyz((np.pi/4, np.pi/4, np.pi))
    # red_box_1.rotate(R, center=red_box_1.get_center())
    red_box_1.translate((200, vert_gap//2, -1*gap))
    red_box_1_pcd = red_box_1.sample_points_uniformly(number_of_points=num_points)

    red_box_2 = copy.deepcopy(box_mesh)
    red_box_2.paint_uniform_color([1, 0, 0])
    red_box_2.translate((200, 0, 0))
    red_box_2_pcd = red_box_2.sample_points_uniformly(number_of_points=num_points)

    green_box_2 = copy.deepcopy(box_mesh)
    green_box_2.paint_uniform_color([0, 1, 0])
    green_box_2.translate((200, vert_gap, 0))
    green_box_2_pcd = green_box_2.sample_points_uniformly(number_of_points=num_points)

    combined_pcd = red_box_2_pcd + green_box_2_pcd

    green_box_1 = copy.deepcopy(box_mesh)
    green_box_1.paint_uniform_color([0, 1, 0])
    R = green_box_1.get_rotation_matrix_from_xyz((-np.pi/4, -np.pi/4, np.pi))
    # green_box_1.rotate(R, center=green_box_1.get_center())
    green_box_1.translate((200, vert_gap//2, gap))
    green_box_1_pcd = green_box_1.sample_points_uniformly(number_of_points=num_points)

    res_red_1 = alignment.run_color_icp(red_box_1_pcd, combined_pcd)
    red_box_1.transform(res_red_1.transformation)
    res_green_1 = alignment.run_color_icp(green_box_1_pcd, combined_pcd)
    green_box_1.transform(res_green_1.transformation)

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
    o3d.visualization.draw_geometries([red_box_1_pcd, green_box_1_pcd, red_box_1, green_box_1, combined_pcd, axis])
    # o3d.visualization.draw_geometries([red_box_1, green_box_1, combined_pcd, axis])

  case 7:
    CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)

    device_transforms = GetAvgDeviceRvecTvecs(1)

    # Instance seg detectron2 congig
    whole_finger_seg_config = get_cfg()
    whole_finger_seg_config.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    whole_finger_seg_config.merge_from_file(RBG_VAL_CONFIG_PATH)
    is_depth = len(whole_finger_seg_config.MODEL.PIXEL_MEAN) == 4
    custom_metadata = MetadataCatalog.get("multi_finger")
    MetadataCatalog.get("multi_finger").thing_classes = ["Blue", "Gray", "Red", "Yellow"]

    xyz, rgb, device_bitmasks = getInstanceSegmentedPointCloud(whole_finger_seg_config, "multi_finger", 3)
    xyz = np.vstack(xyz)
    rgb = np.vstack(rgb)
    # print(f"xyz: {len(xyz)}")
    # print(f"rgb: {len(rgb)}")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    # print(f"orginal: {len(pcd.points)}")
    
    # xyz, rgb, device_bitmasks = getInstanceSegmentedPointCloud(whole_finger_seg_config, "multi_finger", 3, bilat_smoothing=True)
    # xyz = np.vstack(xyz)
    # rgb = np.vstack(rgb)
    # # print(f"xyz: {len(xyz)}")
    # # print(f"rgb: {len(rgb)}")
    # pcd_bilat = o3d.geometry.PointCloud()
    # pcd_bilat.points = o3d.utility.Vector3dVector(xyz)
    # pcd_bilat.colors = o3d.utility.Vector3dVector(rgb)
    
    # xyz, rgb, device_bitmasks = getInstanceSegmentedPointCloud(whole_finger_seg_config, "multi_finger", 3, median_filter=True)
    # xyz = np.vstack(xyz)
    # rgb = np.vstack(rgb)
    # # print(f"xyz: {len(xyz)}")
    # # print(f"rgb: {len(rgb)}")
    # pcd_median_blur = o3d.geometry.PointCloud()
    # pcd_median_blur.points = o3d.utility.Vector3dVector(xyz)
    # pcd_median_blur.colors = o3d.utility.Vector3dVector(rgb)

    all_point_clouds = [pcd]
    all_meshs = []
    dist = 300

    # voxel_down_sample
    voxel_size = 5
    temp = copy.deepcopy(pcd)
    temp = temp.voxel_down_sample(voxel_size)
    temp.translate((1*dist, 0, 0))
    all_point_clouds.append(temp)

    # remove_statistical_outlier
    temp = copy.deepcopy(pcd)
    temp, ind = temp.remove_statistical_outlier(nb_neighbors=10, std_ratio=0.05)
    temp.translate((2*dist, 0, 0))
    all_point_clouds.append(temp)

    # remove_radius_outlier
    temp = copy.deepcopy(pcd)
    temp, ind = temp.remove_radius_outlier(
      nb_points=40,   # require at least this many neighbors
      radius=5.0      # mm or world units
    )
    temp.translate((3*dist, 0, 0))
    all_point_clouds.append(temp)
    
    # pcd_bilat.translate((0, 250, 0))
    # all_point_clouds.append(pcd_bilat)
    # print(f"pcd_bilat: {len(pcd_bilat.points)}")
    
    
    # pcd_median_blur.translate((0, 500, 0))
    # all_point_clouds.append(pcd_median_blur)
    # print(f"pcd_median_blur: {len(pcd_median_blur.points)}")

    # # estimate_normals then mesh
    # voxel_size = 5
    # temp = copy.deepcopy(pcd)
    # temp.estimate_normals(
    #   search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30)
    # )
    # mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
    #   temp, depth=8
    # )
    # mesh.translate((1000, 250, 0))
    # all_meshs.append(mesh)

    # mesh.compute_vertex_normals()
    # mesh = mesh.filter_smooth_simple(number_of_iterations=5)
    # mesh.compute_vertex_normals()
    # temp = mesh.sample_points_poisson_disk(number_of_points=200000)
    # temp.translate((1000, 0, 0))
    # all_point_clouds.append(temp)

    grid_pcd = makeCharucoGridPointCloud(50)

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
    # all_meshs = unaligned_models + aligned_models
    # all_items = all_meshs + all_point_clouds
    all_items = all_point_clouds + [pcd, axis] + all_meshs
    o3d.visualization.draw_geometries(all_items)

  case 8:
    CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)

    device_transforms = GetAvgDeviceRvecTvecs(1)

    whole_finger_seg_config = get_cfg()
    whole_finger_seg_config.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    whole_finger_seg_config.merge_from_file(RBG_VAL_CONFIG_PATH)
    is_depth = len(whole_finger_seg_config.MODEL.PIXEL_MEAN) == 4
    custom_metadata = MetadataCatalog.get("multi_finger")
    MetadataCatalog.get("multi_finger").thing_classes = ["Blue", "Gray", "Red", "Yellow"]

    xyz, rgb, device_bitmasks = getInstanceSegmentedPointCloud(whole_finger_seg_config, "multi_finger", 3)
    xyz = np.vstack(xyz)
    rgb = np.vstack(rgb)
    # print(f"xyz: {len(xyz)}")
    # print(f"rgb: {len(rgb)}")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)

    xyz, rgb, device_bitmasks = getInstanceSegmentedPointCloud(whole_finger_seg_config, "multi_finger", 3, None, True)
    xyz = np.vstack(xyz)
    rgb = np.vstack(rgb)
    # print(f"xyz: {len(xyz)}")
    # print(f"rgb: {len(rgb)}")
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(xyz)
    pcd2.colors = o3d.utility.Vector3dVector(rgb)
    pcd2.translate((250, 0, 0))

    grid_pcd = makeCharucoGridPointCloud(50)

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
    o3d.visualization.draw_geometries([pcd, pcd2, grid_pcd, axis])
  case 9:
    CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)

    device_transforms = GetAvgDeviceRvecTvecs(1)

    # Instance seg detectron2 congig
    whole_finger_seg_config = get_cfg()
    whole_finger_seg_config.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    whole_finger_seg_config.merge_from_file(RBG_VAL_CONFIG_PATH)
    is_depth = len(whole_finger_seg_config.MODEL.PIXEL_MEAN) == 4
    custom_metadata = MetadataCatalog.get("multi_finger")
    MetadataCatalog.get("multi_finger").thing_classes = ["Blue", "Gray", "Red", "Yellow"]

    xyz, rgb, device_bitmasks = getInstanceSegmentedPointCloud(whole_finger_seg_config, "multi_finger", 3, None, True)
    xyz = np.vstack(xyz)
    rgb = np.vstack(rgb)
    # print(f"xyz: {len(xyz)}")
    # print(f"rgb: {len(rgb)}")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)

    # voxel_down_sample
    voxel_size = 0.5
    pcd = pcd.voxel_down_sample(voxel_size)

    # remove_statistical_outlier
    pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

    pcd.estimate_normals(
      search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30)
    )

    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)

    # # remove_radius_outlier
    # pcd, ind = pcd.remove_radius_outlier(
    #   nb_points=30,   # require at least this many neighbors
    #   radius=5.0      # mm or world units
    # )

    # Edge detection via normal difference
    edges = []
    threshold = np.deg2rad(60)  # e.g. 30° sharpness
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)

    for i, n in enumerate(normals):
        [_, idx, _] = pcd_tree.search_knn_vector_3d(points[i], 20)
        for j in idx:
            angle = np.arccos(np.clip(np.dot(n, normals[j]), -1.0, 1.0))
            if np.deg2rad(80) < angle < np.deg2rad(100):
                edges.append(points[i])
                break

    edge_pcd = o3d.geometry.PointCloud()
    edge_pcd.points = o3d.utility.Vector3dVector(np.array(edges))

    unaligned_models = []
    aligned_models = []
    model_point_clouds = []
    origin = [0, 0, 0]
    color_count = 0
    models = alignment.GetFingerModelsFromDir("/home/anyone/Documents/masters/object_detection/3d_models/finger/fingers_ply")
    for colorstr, color_meshs in models.items():
      for partstr, part in color_meshs.items():
        mesh = part
        transform = np.eye(4)
        match colorstr:
          case 'blue':
            R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
            mesh.rotate(R, center=origin)
            transform  = alignment.create_transformation_matrix(
              translation=[160, 100, -35]
            )
          case 'yellow':
            R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
            mesh.rotate(R, center=origin)
            transform  = alignment.create_transformation_matrix(
              translation=[150, 265, -35]
            )
          case 'gray':
            transform  = alignment.create_transformation_matrix(
              translation=[70, 180, -35]
            )
          case 'red':
            transform  = alignment.create_transformation_matrix(
              translation=[230, 190, -35]
            )
        mesh.transform(transform)
        mesh.paint_uniform_color([0, 1, 0])
        unaligned_models.append(mesh)
        transformations, model_pcd = alignment.align_model_to_pointcloud_icp(mesh, pcd)
        # res = alignment.run_color_icp(model_pcd, pcd)
        model_point_clouds.append(model_pcd)

        aligned_model = copy.deepcopy(mesh)
        for transform in transformations:
          aligned_model = aligned_model.transform(transform)
        aligned_model.paint_uniform_color([1, 0, 0])
        aligned_models.append(aligned_model)
        print(f"{colorstr} {partstr} done")
      color_count += 1

    grid_pcd = makeCharucoGridPointCloud(50)
    all_meshs = unaligned_models + aligned_models
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
    all_items =  all_meshs + model_point_clouds + [pcd, grid_pcd,  axis]
    o3d.visualization.draw_geometries(all_items)
  case 10:
    CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)

    device_transforms = GetAvgDeviceRvecTvecs(1)

    whole_finger_training_config = {}
    with open(FINGER_WHOLE_CONFIG_FILE) as json_file:
      whole_finger_training_config = json.load(json_file)

    dataset_names = []
    merged_name = ""
    for dataset in whole_finger_training_config["datasets"]:
      dataset_names.append(dataset["name"])
    merged_name = "+".join(dataset_names)

    whole_finger_seg_cfg = get_cfg()
    whole_finger_seg_cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    whole_finger_seg_cfg.merge_from_file(RBG_VAL_CONFIG_PATH)
    whole_finger_seg_custom_metadata = MetadataCatalog.get(merged_name)
    MetadataCatalog.get(merged_name).thing_classes = ["Blue", "Gray", "Red", "Yellow"]
    metadata = MetadataCatalog.get(merged_name)
    class_names = metadata.thing_classes

    # get fingers pointcloud
    xyz, rgb, device_masks = getInstanceSegmentedPointCloud(whole_finger_seg_cfg, merged_name , 3, None, True)
    xyz = np.vstack(xyz)
    rgb = np.vstack(rgb)
    # print(f"xyz: {len(xyz)}")
    # print(f"rgb: {len(rgb)}")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    # voxel_down_sample
    voxel_size = 0.5
    pcd = pcd.voxel_down_sample(voxel_size)
    # remove_statistical_outlier
    pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)
    pcd.estimate_normals(
      search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30)
    )

    training_config = {}
    with open(FINGER_KEYPOINT_CONFIG_FILE) as json_file:
      training_config = json.load(json_file)

    dataset_names = []
    merged_name = ""
    for dataset in training_config["datasets"]:
      dataset_names.append(dataset["name"])
    merged_name = "+".join(dataset_names)

    keypoints_cfg = get_cfg()
    keypoints_cfg.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
    keypoints_cfg.merge_from_file(FINGER_KEYPOINT_AXIS_VAL_CONFIG_PATH)

    is_depth = len(keypoints_cfg.MODEL.PIXEL_MEAN) == 4

    custom_metadata = MetadataCatalog.get(merged_name)
    MetadataCatalog.get(merged_name).keypoint_names = training_config["keypoint_names"]
    MetadataCatalog.get(merged_name).keypoint_flip_map = [tuple(training_config["keypoint_flip_map"])]
    MetadataCatalog.get(merged_name).thing_classes = training_config["thing_classes"]

    if len(training_config.keys()) > 0:
      finger_axis = defaultdict(
        lambda: defaultdict(list)
      )

      num_detected = 0
      while(num_detected < 6):
        all_frames = realsense_camera.get_frames()

        num_detected = 0
        for serial, frame in all_frames.items():
          if serial not in ["211422061480", "211422062075"]: continue
          detected_axis, num_detected, part_list = getJointAxisKeypoints(keypoints_cfg, frame, merged_name, realsense_camera, serial, training_config["axis_dimensions"], device_transforms)

          # filter parts into their respective colors/segmentation classes
          for part in part_list:
            for color, mask in device_masks[serial].items():
              keypoint_x, keypoint_y = part['center_pixel_coord'][0], part['center_pixel_coord'][1]
              if helpers.has_overlap(mask, keypoint_x, keypoint_y, 4):
                finger_axis[color.lower()][part["name"]].append(part)

      for color, parts in finger_axis.items():
        print(f"{color}:")
        for part_name, part in parts.items():
          print(f"    {part_name}")

      unaligned_models = []
      aligned_models = []
      axis_points = []
      axis_point_colours = []
      model_axis = []
      origin = [0, 0, 0]
      color_count = 0
      models = alignment.GetFingerModelsFromDir("/home/anyone/Documents/masters/object_detection/3d_models/finger/fingers_ply")
      for colorstr, color_meshs in models.items():
        for partstr, part in color_meshs.items():
          mesh, path = part
          transform = np.eye(4)
          match colorstr:
            case 'blue':
              R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
              mesh.rotate(R, center=origin)
            case 'yellow':
              R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
              mesh.rotate(R, center=origin)

          if not (finger_axis[colorstr] and finger_axis[colorstr][partstr]): continue
          real_world_coord = finger_axis[colorstr][partstr][0]['keypoints']['center'][0]
          unaligned_models.append(mesh)

          for keypoint_name in training_config["keypoint_names"]:
            axis_points.append(finger_axis[colorstr][partstr][0]['keypoints'][keypoint_name][0])
            axis_point_colours.append(training_config["keypoint_colors"][keypoint_name])

          # if colorstr != "blue": continue
          print(f"{colorstr} {partstr} reprojection error: {finger_axis[colorstr][partstr][0]['pnp_reprojection_err']}")

          # translate
          real_world_coord = np.array(real_world_coord)
          current_center = mesh.get_center()
          translation = real_world_coord - current_center
          mesh.translate(translation)
          transform = None
          if colorstr == "blue" or colorstr == "gray":
            mesh.translate((15, 15, 0))
          else:
            mesh.translate((-15, -15, 0))

          # rotate
          offset_center = mesh.get_center() + np.array([-14, -10, -20])  # 10 units in Y
          axis = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=20,            # length of the axes
            origin=offset_center
          )
          model_axis.append(axis)
          # mesh.rotate(finger_axis[colorstr][partstr][0]['rotation'], center=offset_center)

          # # mesh to pointcloud with normal
          # model_pcd = mesh.sample_points_poisson_disk(number_of_points=20000)
          # pcd.estimate_normals(
          #   search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30)
          # )

          transformations, model_pcd = alignment.align_model_to_pointcloud_icp(mesh, pcd)
          # res = alignment.run_color_icp(model_pcd, pcd)

          aligned_model = copy.deepcopy(mesh)
          for transform in transformations:
            aligned_model = aligned_model.transform(transform)
          # aligned_model = aligned_model.transform(res.transformation)
          aligned_model.paint_uniform_color([1, 0, 0])
          aligned_models.append(aligned_model)
          print(f"{colorstr} {partstr} done")


      axis_pcd = o3d.geometry.PointCloud()
      axis_pcd.points = o3d.utility.Vector3dVector(np.vstack(axis_points))
      axis_pcd.colors = o3d.utility.Vector3dVector(np.vstack(axis_point_colours))

      grid_pcd = makeCharucoGridPointCloud(50)

      axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
      # all_meshs = unaligned_models + aligned_models
      # all_items = all_meshs + all_point_clouds
      all_items = aligned_models + model_axis + [pcd, grid_pcd, axis]
      o3d.visualization.draw_geometries(all_items)
  
  case 11:
    CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)

    device_transforms = GetAvgDeviceRvecTvecs()

    whole_finger_training_config = {}
    with open(FINGER_WHOLE_CONFIG_FILE) as json_file:
      whole_finger_training_config = json.load(json_file)

    dataset_names = []
    merged_name = ""
    for dataset in whole_finger_training_config["datasets"]:
      dataset_names.append(dataset["name"])
    merged_name = "+".join(dataset_names)

    whole_finger_seg_cfg = get_cfg()
    whole_finger_seg_cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    whole_finger_seg_cfg.merge_from_file(RBG_VAL_CONFIG_PATH)
    whole_finger_seg_custom_metadata = MetadataCatalog.get(merged_name)
    MetadataCatalog.get(merged_name).thing_classes = ["Blue", "Gray", "Red", "Yellow"]
    metadata = MetadataCatalog.get(merged_name)
    class_names = metadata.thing_classes

    capture_pcds = {}
    voxel_size=1
    frames = realsense_camera.get_frames()
    count = 0
    for serial, frame_obj in frames.items():
      color_image = frame_obj["color_image"]
      depth_image = frame_obj["depth_image"]

      h, w = depth_image.shape
      xx, yy = np.meshgrid(np.arange(w), np.arange(h))
      depth = depth_image.flatten()

      # Filter out invalid depth (e.g., 0)
      valid = depth > 0
      xx = xx.flatten()[valid]
      yy = yy.flatten()[valid]
      depth = depth[valid]

      pixel_coords = np.stack([xx, yy], axis=1)
      world_coords_curr = p2w.pixel_to_world(
        pixel_coords, depth,
        realsense_camera.devices[serial][realsense_camera.CAMERA_MATRIX_KEY],
        device_transforms[serial][RVEC_KEY],
        device_transforms[serial][TVEC_KEY],
      )
      colors_curr = color_image[yy, xx][:, [2, 1, 0]].astype(np.float32) / 255.0

      xyzrgb = np.column_stack((world_coords_curr, colors_curr))
      world_coords = helpers.FilterDistance(xyzrgb, [280, 350, 0])

      world_coords, colors = np.split(world_coords, [3], axis=1)
      world_coords = np.vstack(world_coords)
      colors = np.vstack(colors)

      curr_pcd = o3d.geometry.PointCloud()
      curr_pcd.points = o3d.utility.Vector3dVector(world_coords)
      curr_pcd.colors = o3d.utility.Vector3dVector(colors)

      pcd_down = curr_pcd.voxel_down_sample(voxel_size)
      # pcd_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))

      capture_pcds[serial]= pcd_down

    # for serial, pcd in capture_pcds.items():
    #   print(f"serial: {serial}\npcd: {pcd}")

    target_pcd = capture_pcds["211422061480"]
    cumulative_target = copy.deepcopy(target_pcd)
    cumulative_target_with_color_icp = copy.deepcopy(target_pcd)
    for serial in ["211222063916", "211422062075", "827312072339"]:
      print(f"serial: {serial}\npcd: {capture_pcds[serial]}")
      source_pcd = capture_pcds[serial]

      reg_p2p = o3d.pipelines.registration.registration_icp(
        source_pcd, cumulative_target, 7,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80)
      )
      transformed_source_pcd = copy.deepcopy(source_pcd)
      transformed_source_pcd.transform(reg_p2p.transformation)
      cumulative_target += transformed_source_pcd

      cumulative_target_with_normals = copy.deepcopy(cumulative_target_with_color_icp)
      cumulative_target_with_normals.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
      transformed_source_pcd_with_normals = copy.deepcopy(transformed_source_pcd)
      transformed_source_pcd_with_normals.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))

      # Colored ICP is better if you have RGB
      reg_p2p = o3d.pipelines.registration.registration_colored_icp(
        transformed_source_pcd_with_normals, cumulative_target_with_normals,
        max_correspondence_distance=voxel_size,   # use voxel_size here
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
          relative_fitness=1e-5,
          relative_rmse=1e-5,
          max_iteration=50
        )
      )
      transformed_source_pcd.transform(reg_p2p.transformation)
      cumulative_target_with_color_icp += transformed_source_pcd
      # cumulative_target = curr_pcd.voxel_down_sample(voxel_size)
      # cumulative_target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    print(f"cumulative_target: {cumulative_target}")
    grid_pcd = makeCharucoGridPointCloud(50)

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)

    cumulative_target.translate((500, 0, 0))
    cumulative_target_with_color_icp.translate((1000, 0, 0))

    o3d.visualization.draw_geometries(list(capture_pcds.values()) + [cumulative_target, cumulative_target_with_color_icp, axis])

  case 12:
    CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)

    device_transforms = GetAvgDeviceRvecTvecs()

    whole_finger_training_config = {}
    with open(FINGER_WHOLE_CONFIG_FILE) as json_file:
      whole_finger_training_config = json.load(json_file)

    dataset_names = []
    merged_name = ""
    for dataset in whole_finger_training_config["datasets"]:
      dataset_names.append(dataset["name"])
    merged_name = "+".join(dataset_names)

    whole_finger_seg_cfg = get_cfg()
    whole_finger_seg_cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    whole_finger_seg_cfg.merge_from_file(RBG_VAL_CONFIG_PATH)
    whole_finger_seg_custom_metadata = MetadataCatalog.get(merged_name)
    MetadataCatalog.get(merged_name).thing_classes = ["Blue", "Gray", "Red", "Yellow"]
    metadata = MetadataCatalog.get(merged_name)
    class_names = metadata.thing_classes

    device_alignment_transforms = getDeviceAlignmentTransformation(realsense_camera, device_transforms)

    print(device_alignment_transforms)

    xyz, rgb, device_masks = getInstanceSegmentedPointCloud(whole_finger_seg_cfg, merged_name , 3, device_alignment_transforms, True)
    xyz = np.vstack(xyz)
    rgb = np.vstack(rgb)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    voxel_size = 0.5
    pcd = pcd.voxel_down_sample(voxel_size)
    pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

    training_config = {}
    with open(FINGER_KEYPOINT_CONFIG_FILE) as json_file:
      training_config = json.load(json_file)

    dataset_names = []
    merged_name = ""
    for dataset in training_config["datasets"]:
      dataset_names.append(dataset["name"])
    merged_name = "+".join(dataset_names)

    keypoints_cfg = get_cfg()
    keypoints_cfg.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
    keypoints_cfg.merge_from_file(FINGER_KEYPOINT_AXIS_VAL_CONFIG_PATH)

    is_depth = len(keypoints_cfg.MODEL.PIXEL_MEAN) == 4

    custom_metadata = MetadataCatalog.get(merged_name)
    MetadataCatalog.get(merged_name).keypoint_names = training_config["keypoint_names"]
    MetadataCatalog.get(merged_name).keypoint_flip_map = [tuple(training_config["keypoint_flip_map"])]
    MetadataCatalog.get(merged_name).thing_classes = training_config["thing_classes"]

    if len(training_config.keys()) > 0:
      finger_axis = defaultdict(
        lambda: defaultdict(list)
      )

      num_detected = 0
      while(num_detected < 6):
        all_frames = realsense_camera.get_frames()

        num_detected = 0
        for serial, frame in all_frames.items():
          if serial not in ["211422061480", "211422062075"]: continue
          detected_axis, num_detected, part_list = getJointAxisKeypoints(keypoints_cfg, frame, merged_name, realsense_camera, serial, training_config["axis_dimensions"], device_transforms)

          # filter parts into their respective colors/segmentation classes
          for part in part_list:
            for color, mask in device_masks[serial].items():
              keypoint_x, keypoint_y = part['center_pixel_coord'][0], part['center_pixel_coord'][1]
              if helpers.has_overlap(mask, keypoint_x, keypoint_y, 10):
                finger_axis[color.lower()][part["name"]].append(part)

      for color, parts in finger_axis.items():
        print(f"{color}:")
        for part_name, part in parts.items():
          print(f"    {part_name}")

      unaligned_models = []
      aligned_models = []
      axis_points = []
      axis_point_colours = []
      model_axis = []
      origin = [0, 0, 0]
      color_count = 0
      models = alignment.GetFingerModelsFromDir("/home/anyone/Documents/masters/object_detection/3d_models/finger/fingers_ply", 10)
      for colorstr, color_meshs in models.items():
        for partstr, part in color_meshs.items():
          mesh= part
          transform = np.eye(4)
          match colorstr:
            case 'blue':
              R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
              mesh.rotate(R, center=origin)
            case 'yellow':
              R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
              mesh.rotate(R, center=origin)
          if not (finger_axis[colorstr] and finger_axis[colorstr][partstr]): continue
          real_world_coord = finger_axis[colorstr][partstr][0]['keypoints']['center'][0]
          unaligned_models.append(mesh)

          for keypoint_name in training_config["keypoint_names"]:
            axis_points.append(finger_axis[colorstr][partstr][0]['keypoints'][keypoint_name][0])
            axis_point_colours.append(training_config["keypoint_colors"][keypoint_name])

          # print(f"{colorstr} {partstr} reprojection error: {finger_axis[colorstr][partstr][0]['pnp_reprojection_err']}")

          # translate
          real_world_coord = np.array(real_world_coord)
          current_center = mesh.get_center()
          translation = real_world_coord - current_center
          mesh.translate(translation)
          transform = None
          if colorstr == "blue" or colorstr == "gray":
            mesh.translate((15, 15, 0))
          else:
            mesh.translate((-15, -15, 0))

          icp_method_count = 0
          pcd_copies = []
          for icp_method in ['point', 'plane', 'color']:
            transformations, model_pcd, rmse = alignment.align_model_to_pointcloud_icp_sel(mesh, pcd, icp_method)
            aligned_model = copy.deepcopy(mesh)
            for transform in transformations:
              aligned_model = aligned_model.transform(transform)
              aligned_model = aligned_model.translate([icp_method_count*300, 0, 0])
              
              pcd_copy = copy.deepcopy(pcd)
              pcd_copy.translate([icp_method_count*300, 0, 0])
              pcd_copies.append(pcd_copy)
              
            aligned_model.paint_uniform_color([1, 0, 0])
            aligned_models.append(aligned_model)
            print(f"{colorstr} {partstr} {icp_method} rmse: {rmse}")
            
            icp_method_count += 1

      axis_pcd = o3d.geometry.PointCloud()
      axis_pcd.points = o3d.utility.Vector3dVector(np.vstack(axis_points))
      axis_pcd.colors = o3d.utility.Vector3dVector(np.vstack(axis_point_colours))

      grid_pcd = makeCharucoGridPointCloud(50)

      axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
      all_items = aligned_models + pcd_copies + [axis]
      o3d.visualization.draw_geometries(all_items)

  case 13:
    models = alignment.GetFingerModelsFromDir("/home/anyone/Documents/masters/object_detection/3d_models/finger/fingers_ply", 11, False, True)
    model_meshs = [pcdObj['model'] for pcdObj in models]
    center_points = []
    model_pcds = []
    for i in range(len(model_meshs)):
      mesh = model_meshs[i]
      mesh.translate([i*100, 0, 0])
      center = mesh.get_center()
      mesh_pcd = mesh.sample_points_uniformly(number_of_points=5000)
      model_pcds.append(mesh_pcd)
      center_points.append(center)

    centers_pcd = o3d.geometry.PointCloud()
    centers_pcd.points = o3d.utility.Vector3dVector(center_points)
    centers_pcd.colors = o3d.utility.Vector3dVector([[0, 1, 0] for _ in range(len(center_points))])

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=40)
    all_items = model_pcds + [centers_pcd, axis]

    print(all_items)
    o3d.visualization.draw_geometries(all_items)
    
  case 14:
    models = alignment.GetFingerModelsFromDir("/home/anyone/Documents/masters/object_detection/3d_models/finger/fingers_ply", 11, flatten=True, hard_code_init=True)
    model_pcds = []
    origin = [0, 0, 0]
    for part in models:
      path, mesh = part.values()
      colorstr, part_name = path
      transform = np.eye(4)
      R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
      mesh.rotate(R, center=origin)
      
      match colorstr:
        case 'blue':
          R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
          # mesh.rotate(R, center=origin)
          transform  = alignment.create_transformation_matrix(
            translation=[150, 100, -40]
          )
        case 'yellow':
          R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
          # mesh.rotate(R, center=origin)
          transform  = alignment.create_transformation_matrix(
            translation=[150, 280, -40]
          )
        case 'gray':
          transform  = alignment.create_transformation_matrix(
            translation=[60, 180, -40]
          )
        case 'red':
          transform  = alignment.create_transformation_matrix(
            translation=[240, 200, -40]
          )
      mesh.transform(transform)
      model_pcds.append(mesh)

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=40)
    all_items = model_pcds + [axis]
    o3d.visualization.draw_geometries(all_items)

  case 15:
    CC = cc(SQUARE_LENGTH=40, MARKER_LENGTH=20, SQUARES_VERTICALLY=7, SQUARES_HORIZONTALLY=10)

    device_transforms = GetAvgDeviceRvecTvecs()

    whole_finger_training_config = {}
    with open(FINGER_WHOLE_CONFIG_FILE) as json_file:
      whole_finger_training_config = json.load(json_file)

    dataset_names = []
    merged_name = ""
    for dataset in whole_finger_training_config["datasets"]:
      dataset_names.append(dataset["name"])
    merged_name = "+".join(dataset_names)

    whole_finger_seg_cfg = get_cfg()
    whole_finger_seg_cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    whole_finger_seg_cfg.merge_from_file(RBG_VAL_CONFIG_PATH)
    whole_finger_seg_custom_metadata = MetadataCatalog.get(merged_name)
    MetadataCatalog.get(merged_name).thing_classes = ["Blue", "Gray", "Red", "Yellow"]
    metadata = MetadataCatalog.get(merged_name)
    class_names = metadata.thing_classes

    device_alignment_transforms = getDeviceAlignmentTransformation(realsense_camera, device_transforms)

    print(device_alignment_transforms)

    xyz, rgb, device_masks = getInstanceSegmentedPointCloud(whole_finger_seg_cfg, merged_name , 3, device_alignment_transforms, True)
    xyz = np.vstack(xyz)
    rgb = np.vstack(rgb)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    voxel_size = 0.5
    pcd = pcd.voxel_down_sample(voxel_size)
    pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2)

    training_config = {}
    with open(FINGER_KEYPOINT_CONFIG_FILE) as json_file:
      training_config = json.load(json_file)

    dataset_names = []
    merged_name = ""
    for dataset in training_config["datasets"]:
      dataset_names.append(dataset["name"])
    merged_name = "+".join(dataset_names)

    keypoints_cfg = get_cfg()
    keypoints_cfg.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
    keypoints_cfg.merge_from_file(FINGER_KEYPOINT_AXIS_VAL_CONFIG_PATH)

    is_depth = len(keypoints_cfg.MODEL.PIXEL_MEAN) == 4

    custom_metadata = MetadataCatalog.get(merged_name)
    MetadataCatalog.get(merged_name).keypoint_names = training_config["keypoint_names"]
    MetadataCatalog.get(merged_name).keypoint_flip_map = [tuple(training_config["keypoint_flip_map"])]
    MetadataCatalog.get(merged_name).thing_classes = training_config["thing_classes"]

    if len(training_config.keys()) > 0:
      finger_axis = defaultdict(
        lambda: defaultdict(list)
      )

      num_detected = 0
      while(num_detected < 6):
        all_frames = realsense_camera.get_frames()

        num_detected = 0
        for serial, frame in all_frames.items():
          if serial not in ["211422061480", "211422062075"]: continue
          detected_axis, num_detected, part_list = getJointAxisKeypoints(keypoints_cfg, frame, merged_name, realsense_camera, serial, training_config["axis_dimensions"], device_transforms)

          # filter parts into their respective colors/segmentation classes
          for part in part_list:
            for color, mask in device_masks[serial].items():
              keypoint_x, keypoint_y = part['center_pixel_coord'][0], part['center_pixel_coord'][1]
              if helpers.has_overlap(mask, keypoint_x, keypoint_y, 10):
                finger_axis[color.lower()][part["name"]].append(part)

      for color, parts in finger_axis.items():
        print(f"{color}:")
        for part_name, part in parts.items():
          print(f"    {part_name}")

      unaligned_models = []
      aligned_models = []
      axis_points = []
      axis_point_colours = []
      model_axis = []
      origin = [0, 0, 0]
      color_count = 0
      models = alignment.GetFingerModelsFromDir("/home/anyone/Documents/masters/object_detection/3d_models/finger/fingers_ply", 10)
      
      for colorstr, color_meshs in models.items():
        for partstr, part in color_meshs.items():
          mesh= part
          transform = np.eye(4)
          match colorstr:
            case 'blue':
              R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
              mesh.rotate(R, center=origin)
            case 'yellow':
              R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi/2))
              mesh.rotate(R, center=origin)
          if not (finger_axis[colorstr] and finger_axis[colorstr][partstr]): continue
          real_world_coord = finger_axis[colorstr][partstr][0]['keypoints']['center'][0]
          unaligned_models.append(mesh)

          for keypoint_name in training_config["keypoint_names"]:
            axis_points.append(finger_axis[colorstr][partstr][0]['keypoints'][keypoint_name][0])
            axis_point_colours.append(training_config["keypoint_colors"][keypoint_name])

          # print(f"{colorstr} {partstr} reprojection error: {finger_axis[colorstr][partstr][0]['pnp_reprojection_err']}")

          # translate
          real_world_coord = np.array(real_world_coord)
          current_center = mesh.get_center()
          translation = real_world_coord - current_center
          mesh.translate(translation)
          transform = None
          if colorstr == "blue" or colorstr == "gray":
            mesh.translate((15, 15, 0))
          else:
            mesh.translate((-15, -15, 0))

          icp_method_count = 0
          pcd_copies = []
          for icp_method in ['point', 'plane', 'color']:
            transformations, model_pcd, rmse = alignment.align_model_to_pointcloud_icp_sel(mesh, pcd, icp_method)
            aligned_model = copy.deepcopy(mesh)
            for transform in transformations:
              aligned_model = aligned_model.transform(transform)
              aligned_model = aligned_model.translate([icp_method_count*300, 0, 0])
              
              pcd_copy = copy.deepcopy(pcd)
              pcd_copy.translate([icp_method_count*300, 0, 0])
              pcd_copies.append(pcd_copy)
              
            aligned_model.paint_uniform_color([1, 0, 0])
            aligned_models.append(aligned_model)
            print(f"{colorstr} {partstr} {icp_method} rmse: {rmse}")
            
            icp_method_count += 1

      axis_pcd = o3d.geometry.PointCloud()
      axis_pcd.points = o3d.utility.Vector3dVector(np.vstack(axis_points))
      axis_pcd.colors = o3d.utility.Vector3dVector(np.vstack(axis_point_colours))

      grid_pcd = makeCharucoGridPointCloud(50)

      axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
      all_items = aligned_models + pcd_copies + [axis]
      o3d.visualization.draw_geometries(all_items)