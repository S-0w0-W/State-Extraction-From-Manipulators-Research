from realsense_camera_d400s.charuco_calibration import CharucoCalibrate as cc
from realsense_camera_d400s.camera_data import RealSenseCameraData as RS
import json
import numpy as np
import os

DEFAULT_IMG_SAVE_LOC = os.getcwd() + "/charuco_calibration_images"
CORNERS_KEY = 'corners'
CORNER_IDS_KEY = 'corner_ids'
CORNERS_JSON_FILENAME = "charuco_corners"
CALIBRATION_JSON_FILENAME = "calibration_data"

def check_type_corners_length(obj):
  corner_id_lengths = []
  for _, type_data in obj.items():
    corner_id_lengths.append(len(type_data["CORNER_IDS_KEY"]))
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
    image_name = str(len(all_corners_dict[type])) if type in all_corners_dict else '0'
    print(type, all_corners_dict[type])
    print(image_name)
    corners, corner_ids = calibrator.getCornersAndIds(type, image, DEFAULT_IMG_SAVE_LOC + '/' + type, image_name)

    type_data = all_corners_dict.setdefault(type, {}) 
    type_data.setdefault("CORNERS_KEY", []).append(corners)
    type_data.setdefault("CORNER_IDS_KEY", []).append(corner_ids)

    all_collected, collected_length = check_type_corners_length(all_corners_dict)
    check_type_corners_length(all_corners_dict)
    if all_collected and collected_length >= 5:
      with open(CORNERS_JSON_FILENAME + ".json", "w") as file:
        json.dump(all_corners_dict, file, default=json_serialize)

      calibration_res = {}
      for type, data in all_corners_dict.items():
        ret, camera_matrix, dist_coeffs, rvecs, tvecs, mean_error = calibrator.get_calibration(type, data["CORNERS_KEY"], data["CORNER_IDS_KEY"])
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

  realsenseCamera.take_photos(imageHandler, DEFAULT_IMG_SAVE_LOC)
  # for entry in os.scandir("/home/anyone/Documents/masters_1/test"):
  #   realsenseCamera.use_images(calibrator, entry, add_to_arr)

if __name__ == "__main__":
  main()

# /usr/bin/Intel.Realsense.DynamicCalibrator
# /usr/bin/Intel.Realsense.CustomRW