from transformers import Sam2VideoModel, Sam2VideoProcessor, Sam2Processor, Sam2Model
import torch, cv2, numpy as np, json, os, math, copy, sys
from skimage.morphology import medial_axis
from transformers.video_utils import load_video

sys.path.insert(0, '/home/anyone/Documents/masters')
from Sam2VidSeg import Sam2VideoSeg

def coco_to_sam2_boxes(coco_data_path):
  """
  Reads a COCO JSON file exported from Roboflow and returns:
  - image_files: [ "img1.jpg", "img2.jpg", ... ]
  - input_boxes: [ [[x1,y1,x2,y2], ...], ... ]
  """
  
  json_path = os.path.join(coco_data_path, "_annotations.coco.json")
  with open(json_path, "r") as f:
    data = json.load(f)

  # Map image_id -> filename
  image_id_to_file = {}
  for img in data["images"]:
    image_id_to_file[img["id"]] = img["file_name"]

  # Map image_id -> list of boxes
  image_id_to_boxes = {img_id: [] for img_id in image_id_to_file.keys()}

  # Parse annotations (bbox format = [x, y, w, h])
  for ann in data["annotations"]:
    img_id = ann["image_id"]
    x, y, w, h = ann["bbox"]

    # Convert COCO box → SAM2 box
    x_min = x
    y_min = y
    x_max = x + w
    y_max = y + h

    image_id_to_boxes[img_id].append([x_min, y_min, x_max, y_max])

  # Generate output lists in consistent order
  image_files = []
  input_boxes = []

  # Sort ensures correct ordering by image id
  for img_id in sorted(image_id_to_file.keys()):
    img = cv2.imread(os.path.join(coco_data_path, image_id_to_file[img_id]))
    image_files.append(img)
    input_boxes.append(image_id_to_boxes[img_id])

  return image_files, input_boxes

def main():
  SERIAL = '211222063916'
  VIDEO_PATH = f"/home/anyone/Documents/masters/tenticle/videos/segment_training/{SERIAL}.mp4"
  SAVE_TENSOR_RES_PATH = f"/home/anyone/Documents/masters/tenticle/tentacle_mask_res"
  os.makedirs(SAVE_TENSOR_RES_PATH, exist_ok=True)
  # save result every n frames
  CHUNK_SIZE = 100

  file_path = f"{SAVE_TENSOR_RES_PATH}/{SERIAL}.pt"
  if os.path.exists(file_path):
    tracked_masks = torch.load(file_path, map_location="cpu")
  else:
    tracked_masks = {}

  # init sam2 video
  device = "cuda" if torch.cuda.is_available() else "cpu"
  model = Sam2VideoModel.from_pretrained("facebook/sam2.1-hiera-large").to(device, dtype=torch.bfloat16)
  processor = Sam2VideoProcessor.from_pretrained("facebook/sam2.1-hiera-large")
  all_video_frames, _ = load_video(VIDEO_PATH)
  first_frame = all_video_frames[0]

  # get only unprocessed frames in save interval
  processed_frames = tracked_masks.keys()
  print(f"processed {len(processed_frames)}/{len(all_video_frames)} frames")
  curr_start_index = len(processed_frames) + 1
  curr_end_index = curr_start_index + CHUNK_SIZE - 1
  video_frames = np.concatenate(([first_frame], all_video_frames[curr_start_index:curr_end_index]), axis=0)

  # init
  inference_session = processor.init_video_session(
    video=video_frames,
    inference_device=device,
    dtype=torch.bfloat16,
  )

  # do first-frame box input
  input_boxes = [
    [525, 133, 724, 553],   # object 1
  ]
  processor.add_inputs_to_inference_session(
    inference_session=inference_session,
    frame_idx=0,
    obj_ids=[1],
    input_boxes=[input_boxes],
  )

  with torch.no_grad():
    outputs = model(inference_session=inference_session, frame_idx=0)

  video_res_masks = processor.post_process_masks(
    [outputs.pred_masks],
    original_sizes=[[inference_session.video_height, inference_session.video_width]],
    binarize=False,
  )[0]

  # propagate
  for out in model.propagate_in_video_iterator(inference_session):
    local_idx = out.frame_idx       # starts from 0

    if local_idx == 0:
      continue                     # skip annotated frame

    global_idx = curr_start_index + local_idx - 1

    # postprocess
    mask = processor.post_process_masks(
      [out.pred_masks],
      original_sizes=[[inference_session.video_height, inference_session.video_width]],
      binarize=False,
    )[0].to(torch.float32).cpu()

    tracked_masks[global_idx] = mask

  torch.save(tracked_masks, file_path)

def test():
  # SERIAL = '211422062075'
  SERIAL = '211222063916'
  VIDEO_PATH = f"/home/anyone/Documents/masters/tenticle/videos/segment_training/{SERIAL}.mp4"
  SAVE_TENSOR_RES_PATH = f"/home/anyone/Documents/masters/tenticle/tentacle_mask_res/{SERIAL}"
  os.makedirs(SAVE_TENSOR_RES_PATH, exist_ok=True)

  video, _ = load_video(VIDEO_PATH)
  video = video[::5]

  cv2.imshow(f"mask frame", video[0])
  cv2.waitKey(0)
  # [[525, 133, 724, 553]]


  sam2_obj = Sam2VideoSeg(
    video,
    SAVE_TENSOR_RES_PATH,
    [[525, 133, 724, 553]], # top
    # [[531, 98, 770, 581]], # side
  )

  sam2_obj.initialize()
  sam2_obj.propagate_through_video()

if __name__ == "__main__":
  torch.cuda.empty_cache()  # releases unneeded memory
  # main()
  test()