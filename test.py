from realsense_camera_d400s.charuco_calibration import CharucoCalibrate as cc
from realsense_camera_d400s.camera_data import RealSenseCameraData as RS

def check_type_corners_length(obj):
  all(i == list[0] for i in list)
  corner_id_lengths = []
  for _, type_data in obj.items():
    corner_id_lengths.append(type_data['corner_ids']) 
  
  is_same =  all(i == corner_id_lengths[0] for i in corner_id_lengths)
  return is_same, corner_id_lengths[0] if is_same else -1

def main():
  calibrator = cc()
  calibrator.show_board()
  realsenseCamera =  RS()

  all_corners_dict = {}
  def add_to_arr(corners, corner_ids, type):
    type_data = all_corners_dict.setdefault(type, {})
    type_data.setdefault("corners", []).append(corners)
    type_data.setdefault("corner_ids", []).append(corners)

    all_collected, collected_length = check_type_corners_length(all_corners_dict)
    if all_collected and collected_length >= 20:
      ret, camera_matrix, dist_coeffs, rvecs, tvecs = calibrator.get_calibration(allCorners, allCornerIds)
      type_data.setdefault("corners", {}) = {ret, camera_matrix, dist_coeffs, rvecs, tvecs}

  realsenseCamera.take_photos("/home/anyone/Documents/masters/test", add_to_arr)
  
  


if __name__ == "__main__":
  main()