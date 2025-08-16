from realsense_camera_d400s.charuco_calibration import CharucoCalibrate as cc
from realsense_camera_d400s.camera_data import RealSenseCameraData as RS
import json
import numpy as np
import os
import cv2
from PIL import Image

DEFAULT_IMG_SAVE_LOC = os.getcwd() + "/charuco_calibration_images"
CORNERS_KEY = 'corners'
CORNER_IDS_KEY = 'corner_ids'

CAMERA_STREAM_COLOUR_KEY = 'color'
CAMERA_STREAM_LEFT_KEY = 'depth_left'
CAMERA_STREAM_RIGHT_KEY = 'depth_right'

CAMERA_MATRIX_KEY = 'camera_matrix'
DISTORTION_COEFF_KEY = 'dist_coeffs'
ROTATION_MATRIX_STEREO_KEY = 'rot_matrix_stereo'
TRANSLATION_MATRIX_STEREO_KEY = 'trans_matrix_stereo'
ROTATION_MATRIX_COLOR_KEY = 'rot_matrix_color'
TRANSLATION_MATRIX_COLOR_KEY = 'trans_matrix_color'
MEAN_ERROR_KEY = 'mean_error'

CORNERS_JSON_FILENAME = "charuco_corners"
CALIBRATION_JSON_FILENAME = "calibration_data_after"
CALIBRATION_XML_FILENAME = "rs_calibration_settings"
CALIBRATION_JSON_FILENAME_FACTORY = "calibration_data_factory"

def format_to_realsense_xml(calibration_res_json, save_loc):
  xml_settings = f"""<?xml version="1.0"?>
<Config>
  <param name = "ResolutionLeftRight">
    <value>1920</value>
    <value>1080</value>
  </param>
  <param name = "FocalLengthLeft">
    <value>{calibration_res_json["depth_left"][CAMERA_MATRIX_KEY][0][0]}</value>
    <value>{calibration_res_json["depth_left"][CAMERA_MATRIX_KEY][1][1]}</value>
  </param>
  <param name = "PrincipalPointLeft">
    <value>{calibration_res_json["depth_left"][CAMERA_MATRIX_KEY][0][2]}</value>
    <value>{calibration_res_json["depth_left"][CAMERA_MATRIX_KEY][1][2]}</value>
  </param>
  <param name = "DistortionLeft">
    <value>{calibration_res_json["depth_left"][DISTORTION_COEFF_KEY][0][0]}</value>
    <value>{calibration_res_json["depth_left"][DISTORTION_COEFF_KEY][1][0]}</value>
    <value>{calibration_res_json["depth_left"][DISTORTION_COEFF_KEY][2][0]}</value>
    <value>{calibration_res_json["depth_left"][DISTORTION_COEFF_KEY][3][0]}</value>
    <value>{calibration_res_json["depth_left"][DISTORTION_COEFF_KEY][4][0]}</value>
  </param>
  <param name = "FocalLengthRight">
    <value>{calibration_res_json["depth_right"][CAMERA_MATRIX_KEY][0][0]}</value>
    <value>{calibration_res_json["depth_right"][CAMERA_MATRIX_KEY][1][1]}</value>
  </param>
  <param name = "PrincipalPointRight">
    <value>{calibration_res_json["depth_right"][CAMERA_MATRIX_KEY][0][2]}</value>
    <value>{calibration_res_json["depth_right"][CAMERA_MATRIX_KEY][1][2]}</value>
  </param>
  <param name = "DistortionRight">
    <value>{calibration_res_json["depth_right"][DISTORTION_COEFF_KEY][0][0]}</value>
    <value>{calibration_res_json["depth_right"][DISTORTION_COEFF_KEY][1][0]}</value>
    <value>{calibration_res_json["depth_right"][DISTORTION_COEFF_KEY][2][0]}</value>
    <value>{calibration_res_json["depth_right"][DISTORTION_COEFF_KEY][3][0]}</value>
    <value>{calibration_res_json["depth_right"][DISTORTION_COEFF_KEY][4][0]}</value>
  </param>
  <param name = "RotationLeftRight">
    <value>{calibration_res_json[ROTATION_MATRIX_STEREO_KEY][0][0]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_STEREO_KEY][0][1]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_STEREO_KEY][0][2]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_STEREO_KEY][1][0]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_STEREO_KEY][1][1]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_STEREO_KEY][1][2]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_STEREO_KEY][2][0]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_STEREO_KEY][2][1]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_STEREO_KEY][2][2]}</value>
  </param>
  <param name = "TranslationLeftRight">
    <value>{calibration_res_json[TRANSLATION_MATRIX_STEREO_KEY][0][0]}</value>
    <value>{calibration_res_json[TRANSLATION_MATRIX_STEREO_KEY][1][0]}</value>
    <value>{calibration_res_json[TRANSLATION_MATRIX_STEREO_KEY][2][0]}</value>
  </param>
  <param name = "HasRGB">
    <value>1</value>
  </param>
  <param name = "ResolutionRGB">
    <value>1920</value>
    <value>1080</value>
  </param>
  <param name = "FocalLengthRGB">
    <value>{calibration_res_json["color"][CAMERA_MATRIX_KEY][0][0]}</value>
    <value>{calibration_res_json["color"][CAMERA_MATRIX_KEY][1][1]}</value>
  </param>
  <param name = "PrincipalPointRGB">
    <value>{calibration_res_json["color"][CAMERA_MATRIX_KEY][0][2]}</value>
    <value>{calibration_res_json["color"][CAMERA_MATRIX_KEY][1][2]}</value>
  </param>
  <param name = "DistortionRGB">
    <value>{calibration_res_json["color"][DISTORTION_COEFF_KEY][0][0]}</value>
    <value>{calibration_res_json["color"][DISTORTION_COEFF_KEY][1][0]}</value>
    <value>{calibration_res_json["color"][DISTORTION_COEFF_KEY][2][0]}</value>
    <value>{calibration_res_json["color"][DISTORTION_COEFF_KEY][3][0]}</value>
    <value>{calibration_res_json["color"][DISTORTION_COEFF_KEY][4][0]}</value>
  </param>
  <param name = "RotationLeftRGB">
    <value>{calibration_res_json[ROTATION_MATRIX_COLOR_KEY][0][0]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_COLOR_KEY][0][1]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_COLOR_KEY][0][2]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_COLOR_KEY][1][0]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_COLOR_KEY][1][1]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_COLOR_KEY][1][2]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_COLOR_KEY][2][0]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_COLOR_KEY][2][1]}</value>
    <value>{calibration_res_json[ROTATION_MATRIX_COLOR_KEY][2][2]}</value>
  </param>
  <param name = "TranslationLeftRGB">
    <value>{calibration_res_json[TRANSLATION_MATRIX_COLOR_KEY][0][0]}</value>
    <value>{calibration_res_json[TRANSLATION_MATRIX_COLOR_KEY][1][0]}</value>
    <value>{calibration_res_json[TRANSLATION_MATRIX_COLOR_KEY][2][0]}</value>
  </param>
</Config>"""
    
  with open(save_loc + '.xml', "w") as f:
    f.write(xml_settings)
  print("/usr/bin/Intel.Realsense.CustomRW -w -f " + os.getcwd() + '/' + save_loc + '.xml')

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
  realsenseCamera =  RS()

  all_corners_dict = {}
  def imageHandler(type, image, save_loc):
    image_name = str(len(all_corners_dict[type][CORNER_IDS_KEY])) if type in all_corners_dict else '0'
    corners, corner_ids, _ = calibrator.getCornersAndIds(type, image, save_loc + '/' + type, image_name)

    type_data = all_corners_dict.setdefault(type, {})
    type_data.setdefault(CORNERS_KEY, []).append(corners)
    type_data.setdefault(CORNER_IDS_KEY, []).append(corner_ids)

    all_collected, collected_length = check_type_corners_length(all_corners_dict)
    check_type_corners_length(all_corners_dict)
    if all_collected and collected_length >= realsenseCamera.NUM_IMAGE and len(all_corners_dict.items()) >= 3:
      print("Done")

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
      
      format_to_realsense_xml(calibration_res, CALIBRATION_XML_FILENAME)
  
  options = [
    "Take photos && calibrate",
    "Calibrate existing photos",
    "Calculate re-projection error against validation image set",
    "Show Aruco marker poses",
    "Take photos",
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
      return
  except ValueError:
    print('invalid input')
    return

  match num:
    case 1:
      calibrator.show_board()

      marker_length = input("Aruco marker length: ")
      if marker_length: calibrator.MARKER_LENGTH = marker_length

      checker_square_length = input("Checker square length: ")
      if checker_square_length: calibrator.SQUARE_LENGTH = checker_square_length

      num_images = int(input("Number of calibration images: "))
      if num_images: realsenseCamera.NUM_IMAGE = num_images

      input_save_folder = '/' + input("Name of folder to save photos taken: ")
      save_folder_name = input_save_folder if input_save_folder else '/calibrate'

      realsenseCamera.take_photos(imageHandler, DEFAULT_IMG_SAVE_LOC + save_folder_name)
    case 2:
      input_save_folder = '/' + input("Name of folder to save photos taken: ")
      save_folder_name = input_save_folder if input_save_folder else '/calibrate'

      for type_entry in os.scandir(DEFAULT_IMG_SAVE_LOC + '/calibrate'):
        image_dir = type_entry.path
        for image_entry in os.scandir(image_dir):
          if image_entry.is_file():
            im = np.asanyarray(Image.open(image_entry.path))
            imageHandler(type_entry.name, im, DEFAULT_IMG_SAVE_LOC + save_folder_name)
    case 3:
      with open(CALIBRATION_JSON_FILENAME + ".json") as f:
        saved_calibration_data = json.load(f)

        for type_entry in os.scandir(DEFAULT_IMG_SAVE_LOC + '/verify'):
          calibration_data = saved_calibration_data[type_entry.name]
          print(calibration_data[CAMERA_MATRIX_KEY])

          image_dir = type_entry.path
          mean_error_list = []
          if type_entry.name in saved_calibration_data:
            for image_entry in os.scandir(image_dir):
              if image_entry.is_file():
                im = np.asanyarray(Image.open(image_entry.path))
                
                corners, corner_ids, marked_img_detected = calibrator.getCornersAndIds(type_entry.name, im)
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
        with open(CALIBRATION_JSON_FILENAME + ".json", "w") as file:
          json.dump(saved_calibration_data, file, default=json_serialize)
    case 4:
      print(calibrator.board.getChessboardCorners())
      calibrator.show_board()
      realsenseCamera =  RS()
      color_image, depth_image = realsenseCamera.showArucoMarkerPose()

      corners, corner_ids, _ = calibrator.getCornersAndIds(type, color_image)
      # print(depth_image)
      # print(corners.shape)

      saved_calibration_data = None
      with open(CALIBRATION_JSON_FILENAME + ".json") as f:
        saved_calibration_data = json.load(f)
      print("corners", len(corners))
      all_obj_points = calibrator.board.getChessboardCorners()
      relevent_points = np.array([all_obj_points[id] for id in corner_ids], dtype=np.float32)
      retval, rvec, tvec, inliers = cv2.solvePnPRansac(
        relevent_points,
        corners,
        np.array(saved_calibration_data['color'][CAMERA_MATRIX_KEY]),
        np.array(saved_calibration_data['color'][DISTORTION_COEFF_KEY])
      )
    case 5:
      realsenseCamera =  RS()
      images_save_loc = input("Images save path: ")
      if len(images_save_loc) > 0 and os.path.isdir(images_save_loc):
        realsenseCamera.take_photos(lambda a, b, c: None, images_save_loc, True)
      else:
        return

if __name__ == "__main__":
  main()