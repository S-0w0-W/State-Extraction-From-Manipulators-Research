from realsense_camera_d400s.charuco_calibration import CharucoCalibrate as cc
from realsense_camera_d400s.camera_data import RealSenseCameraData as RS
import json
import numpy as np
import os
from PIL import Image

DEFAULT_IMG_SAVE_LOC = os.getcwd() + "/charuco_calibration_images"
CORNERS_KEY = 'corners'
CORNER_IDS_KEY = 'corner_ids'
MEAN_ERROR_KEY = 'mean_error'
CAMERA_MATRIX_KEY = 'camera_matrix'
DISTORTION_COEFF_KEY = 'dist_coeffs'
ROTATION_MATRIX_STEREO_KEY = 'rot_matrix_stereo'
TRANSLATION_MATRIX_STEREO_KEY = 'trans_matrix_stereo'
ROTATION_MATRIX_COLOR_KEY = 'rot_matrix_color'
TRANSLATION_MATRIX_COLOR_KEY = 'trans_matrix_color'
CORNERS_JSON_FILENAME = "charuco_corners"
CALIBRATION_JSON_FILENAME = "calibration_data_after"
CALIBRATION_JSON_FILENAME_FACTORY = "calibration_data_factory"

def check_type_corners_length(obj):
  corner_id_lengths = []
  for _, type_data in obj.items():
    corner_id_lengths.append(len(type_data[CORNER_IDS_KEY]))
  is_same =  all(i == corner_id_lengths[0] for i in corner_id_lengths)
  return is_same, corner_id_lengths[0] if is_same else -1

def json_serialize(obj):
  if isinstance(obj, np.ndarray):
    return obj.tolist()
  return obj

def main():
  calibrator = cc()
  calibrator.show_board()
  realsenseCamera =  RS()

  all_corners_dict = {}
  def imageHandler(type, image):
    if type in all_corners_dict:
      print(len(all_corners_dict[type][CORNER_IDS_KEY]))
    image_name = str(len(all_corners_dict[type][CORNER_IDS_KEY])) if type in all_corners_dict else '0'
    corners, corner_ids, _ = calibrator.getCornersAndIds(type, image, DEFAULT_IMG_SAVE_LOC + '/calibrate' + '/' + type, image_name)

    type_data = all_corners_dict.setdefault(type, {})
    type_data.setdefault(CORNERS_KEY, []).append(corners)
    type_data.setdefault(CORNER_IDS_KEY, []).append(corner_ids)

    all_collected, collected_length = check_type_corners_length(all_corners_dict)
    check_type_corners_length(all_corners_dict)
    if all_collected and collected_length >= 25 and len(all_corners_dict.items()) >= 3:
      print("Done")
      # for check in all_collected:
      #   print(len())
      # with open(CORNERS_JSON_FILENAME + ".json", "w") as file:
      #   json.dump(all_corners_dict, file, default=json_serialize)

      calibration_res = {}
      for type, data in all_corners_dict.items():
        ret, camera_matrix, dist_coeffs, rvecs, tvecs, stdDeviationsIntrinsics, stdDeviationsExtrinsics = calibrator.get_calibration(type, data[CORNERS_KEY], data[CORNER_IDS_KEY])
        calibration_res.setdefault(type, {
          # "ret": ret,
          "camera_matrix": camera_matrix,
          "dist_coeffs": dist_coeffs,
          # "rvecs": rvecs,
          # "tvecs": tvecs,
          # "stdDeviationsIntrinsics": stdDeviationsIntrinsics,
          # "stdDeviationsExtrinsics": stdDeviationsExtrinsics
        })
      corner_data_left = all_corners_dict["depth_left"]
      corner_data_right = all_corners_dict["depth_right"]
      corner_data_color = all_corners_dict["color"]

      all_object_points = calibrator.board.getChessboardCorners()
      relevant_obj_points = []
      relevant_corners_left = []
      relevant_corners_right = []
      relevant_corners_color = []

      if len(corner_data_left[CORNER_IDS_KEY]) == len(corner_data_right[CORNER_IDS_KEY]):
        for i in range(len(corner_data_left[CORNER_IDS_KEY])):
          curr_corner_ids_left = corner_data_left[CORNER_IDS_KEY][i]
          curr_corner_ids_right = corner_data_right[CORNER_IDS_KEY][i]

          relevant_corners_ids = np.intersect1d(curr_corner_ids_left, curr_corner_ids_right)
          relevant_corner_indexs_left = [idx for idx, id in enumerate(curr_corner_ids_left) if id in relevant_corners_ids]
          relevant_corner_indexs_right = [idx for idx, id in enumerate(curr_corner_ids_right) if id in relevant_corners_ids]

          relevant_obj_points.append(np.array([all_object_points[id] for id in relevant_corners_ids], dtype=np.float32))
          relevant_corners_left.append(np.array([corner_data_left[CORNERS_KEY][i][id] for id in relevant_corner_indexs_left], dtype=np.float32))
          relevant_corners_right.append(np.array([corner_data_right[CORNERS_KEY][i][id] for id in relevant_corner_indexs_right], dtype=np.float32))
      
      rot_matrix, trans_matrix = calibrator.stereoCalibrate(relevant_obj_points, relevant_corners_left, calibration_res["depth_left"], relevant_corners_right, calibration_res["depth_right"])
      calibration_res.setdefault(ROTATION_MATRIX_STEREO_KEY, rot_matrix)
      calibration_res.setdefault(TRANSLATION_MATRIX_STEREO_KEY, trans_matrix)

      relevant_obj_points = []
      relevant_corners_left = []
      if len(corner_data_left[CORNER_IDS_KEY]) == len(corner_data_color[CORNER_IDS_KEY]):
        for i in range(len(corner_data_left[CORNER_IDS_KEY])):
          curr_corner_ids_left = corner_data_left[CORNER_IDS_KEY][i]
          curr_corner_ids_color = corner_data_color[CORNER_IDS_KEY][i]

          relevant_corners_ids = np.intersect1d(curr_corner_ids_left, curr_corner_ids_color)
          relevant_corner_indexs_left = [idx for idx, id in enumerate(curr_corner_ids_left) if id in relevant_corners_ids]
          relevant_corner_indexs_color = [idx for idx, id in enumerate(curr_corner_ids_color) if id in relevant_corners_ids]

          relevant_obj_points.append(np.array([all_object_points[id] for id in relevant_corners_ids], dtype=np.float32))
          relevant_corners_left.append(np.array([corner_data_left[CORNERS_KEY][i][id] for id in relevant_corner_indexs_left], dtype=np.float32))
          relevant_corners_color.append(np.array([corner_data_color[CORNERS_KEY][i][id] for id in relevant_corner_indexs_color], dtype=np.float32))
      
      rot_matrix, trans_matrix = calibrator.stereoCalibrate(relevant_obj_points, relevant_corners_left, calibration_res["depth_left"], relevant_corners_color, calibration_res["depth_right"])
      calibration_res.setdefault(ROTATION_MATRIX_COLOR_KEY, rot_matrix)
      calibration_res.setdefault(TRANSLATION_MATRIX_COLOR_KEY, trans_matrix)

      with open(CALIBRATION_JSON_FILENAME + ".json", "w") as file:
        json.dump(calibration_res, file, default=json_serialize)
  # ========================= calibrate take photos ===========================
  # realsenseCamera.take_photos(imageHandler, DEFAULT_IMG_SAVE_LOC+'/calibrate')

  # ========================= calibrate load photos ===========================
  # for type_entry in os.scandir(DEFAULT_IMG_SAVE_LOC + '/calibrate'):
  #   image_dir = type_entry.path
  #   for image_entry in os.scandir(image_dir):
  #     if image_entry.is_file():
  #       im = np.asanyarray(Image.open(image_entry.path))
  #       imageHandler(type_entry.name, im)

  # ========================= reprojection error load photos ===========================
  with open(CALIBRATION_JSON_FILENAME_FACTORY + ".json") as f:
    saved_calibration_data = json.load(f)

    for type_entry in os.scandir(DEFAULT_IMG_SAVE_LOC + '/verify'):
      calibration_data = saved_calibration_data[type_entry.name]
      print(calibration_data[CAMERA_MATRIX_KEY])

      image_dir = type_entry.path
      mean_error_list = []
      if type_entry.name in saved_calibration_data:
        for image_entry in os.scandir(image_dir):
          if image_entry.is_file():
            # print(image_entry)
            im = np.asanyarray(Image.open(image_entry.path))
            
            corners, corner_ids, marked_img_detected = calibrator.getCornersAndIds(type_entry.name, im)
            # print(calibration_data[CAMERA_MATRIX_KEY])
            mean_error = calibrator.getReprojectionError(
              corners,
              corner_ids,
              np.array(calibration_data[CAMERA_MATRIX_KEY]),
              np.array(calibration_data[DISTORTION_COEFF_KEY]),
              marked_img_detected,
              DEFAULT_IMG_SAVE_LOC + '/projecting_error' + '/' + type_entry.name,
              image_entry.name
            )
            mean_error_list.append(mean_error)

      print(np.mean(mean_error_list))
      calibration_data[MEAN_ERROR_KEY] = np.mean(mean_error_list)
    saved_calibration_data[type_entry.name] = calibration_data
    with open(CALIBRATION_JSON_FILENAME_FACTORY + ".json", "w") as file:
      json.dump(saved_calibration_data, file, default=json_serialize)
    

if __name__ == "__main__":
  main()

# /usr/bin/Intel.Realsense.DynamicCalibrator
# /usr/bin/Intel.Realsense.CustomRW