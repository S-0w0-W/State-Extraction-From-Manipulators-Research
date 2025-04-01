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
MARKED_IMAGE = 'marked_img'
CORNERS_JSON_FILENAME = "charuco_corners"
CALIBRATION_JSON_FILENAME = "calibration_data_AFTER"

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
    print(type)
    print(image_name)
    corners, corner_ids, marked_img = calibrator.getCornersAndIds(type, image, DEFAULT_IMG_SAVE_LOC + '/' + type, image_name)

    type_data = all_corners_dict.setdefault(type, {})
    type_data.setdefault(CORNERS_KEY, []).append(corners)
    type_data.setdefault(CORNER_IDS_KEY, []).append(corner_ids)
    type_data.setdefault(MARKED_IMAGE, []).append(marked_img)

    all_collected, collected_length = check_type_corners_length(all_corners_dict)
    check_type_corners_length(all_corners_dict)
    if all_collected and collected_length >= 20:
      with open(CORNERS_JSON_FILENAME + ".json", "w") as file:
        json.dump(all_corners_dict, file, default=json_serialize)

      calibration_res = {}
      for type, data in all_corners_dict.items():
        ret, camera_matrix, dist_coeffs, rvecs, tvecs, mean_error = calibrator.get_calibration(type, data[CORNERS_KEY], data[CORNER_IDS_KEY], data[MARKED_IMAGE], DEFAULT_IMG_SAVE_LOC)
        calibration_res.setdefault(type, {
          # "ret": ret,
          "camera_matrix": camera_matrix,
          "mean_error": mean_error,
          "dist_coeffs": dist_coeffs,
          # "rvecs": rvecs,
          # "tvecs": tvecs,
        })

      with open(CALIBRATION_JSON_FILENAME + ".json", "w") as file:
        json.dump(calibration_res, file, default=json_serialize)
    
  # ========================= calibrate take photos ===========================
  # realsenseCamera.take_photos(imageHandler, DEFAULT_IMG_SAVE_LOC+'/verify')

  # ========================= calibrate load photos ===========================
  # for type_entry in os.scandir("/home/anyone/Documents/masters_1/test"):
  #   image_dir = type_entry.path
  #   for image_entry in os.scandir(image_dir):
  #     # print(image_entry)
  #     if image_entry.is_file():
  #       print(image_entry)
  #       im = np.asanyarray(Image.open(image_entry.path))

  #       imageHandler(type_entry.name, im)

  # ========================= reprojection error load photos ===========================
  with open(CALIBRATION_JSON_FILENAME + ".json") as f:
    saved_calibration_data = json.load(f)

    for type_entry in os.scandir(DEFAULT_IMG_SAVE_LOC + '/verify'):
      calibration_data = saved_calibration_data[type_entry.name]

      image_dir = type_entry.path
      with open(CALIBRATION_JSON_FILENAME + ".json") as f:
        saved_calibration_data = json.load(f)
        print(saved_calibration_data)

        if type_entry.name in saved_calibration_data:
          for image_entry in os.scandir(image_dir):
            if image_entry.is_file():
              print(image_entry)
              im = np.asanyarray(Image.open(image_entry.path))
              
              corners, corner_ids, marked_img_detected = calibrator.getCornersAndIds(type, im, DEFAULT_IMG_SAVE_LOC + '/' + type_entry.name, image_entry.name)
              
              mean_error = calibrator.getReprojectionError(
                corners,
                corner_ids,
                np.array(calibration_data[CAMERA_MATRIX_KEY]),
                np.array(calibration_data[DISTORTION_COEFF_KEY]),
                marked_img_detected,
                DEFAULT_IMG_SAVE_LOC + '/' + type_entry.name,
                image_entry.name
              )
              
              saved_calibration_data.setdefault(MEAN_ERROR_KEY, mean_error)
    

if __name__ == "__main__":
  main()

# /usr/bin/Intel.Realsense.DynamicCalibrator
# /usr/bin/Intel.Realsense.CustomRW