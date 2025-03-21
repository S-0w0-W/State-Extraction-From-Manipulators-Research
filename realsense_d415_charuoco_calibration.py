from realsense_camera_d400s.charuco_calibration import CharucoCalibrate as cc
from realsense_camera_d400s.camera_data import RealSenseCameraData as RS
import json
import numpy as np

def check_type_corners_length(obj):
  corner_id_lengths = []
  for _, type_data in obj.items():
    corner_id_lengths.append(len(type_data['corner_ids']))
  is_same =  all(i == corner_id_lengths[0] for i in corner_id_lengths)
  return is_same, corner_id_lengths[0] if is_same else -1

def json_serialize(obj):
  if isinstance(obj, np.ndarray):
    return obj.tolist()
  return obj

def main():
  calibrator = cc()
  calibrator.show_board()
  # print(calibrator.board.getChessboardCorners())
  realsenseCamera =  RS()

  all_corners_dict = {}
  def add_to_arr(corners, corner_ids, type):
    type_data = all_corners_dict.setdefault(type, {})
    type_data.setdefault("corners", []).append(corners)
    type_data.setdefault("corner_ids", []).append(corner_ids)

    all_collected, collected_length = check_type_corners_length(all_corners_dict)
    check_type_corners_length(all_corners_dict)
    if all_collected and collected_length >= 5:

      with open("charuco_corners.json", "w") as file:
        json.dump(all_corners_dict, file, default=json_serialize)

      calibration_res = {}
      for type, data in all_corners_dict.items():
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = calibrator.get_calibration(type, data['corners'], data['corner_ids'])
        calibration_res.setdefault(type, {
          "ret": ret,
          "camera_matrix": camera_matrix,
          "dist_coeffs": dist_coeffs,
          "rvecs": rvecs,
          "tvecs": tvecs
        })

      with open("calibration_data.json", "w") as file:
        json.dump(calibration_res, file, default=json_serialize)

      print(len(all_corners_dict['depth_left']['corners']), len(all_corners_dict['depth_right']['corners']))
      # board_corners = 
      stereo_calibration_res = calibrator.stereoCalibrate(
        type,
        all_corners_dict['depth_left']['corners'],
        calibration_res['depth_left'],
        all_corners_dict['depth_right']['corners'],
        calibration_res['depth_right']
      )
      with open("stereo_calibration_data.json", "w") as file:
        json.dump(stereo_calibration_res, file, default=json_serialize)

  realsenseCamera.take_photos("/home/anyone/Documents/masters/test", calibrator, add_to_arr)
  
if __name__ == "__main__":
  main()