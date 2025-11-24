from transformers import Sam2VideoModel, Sam2VideoProcessor, Sam2Processor, Sam2Model
import torch, cv2, numpy as np, json, os, math
from skimage.morphology import medial_axis
torch.cuda.empty_cache()  # releases unneeded memory

SAVE_TENSOR_RES_PATH = "/home/anyone/Documents/masters/tenticle/tentacle_mask"

def overlay_mask(image, mask, color=(0, 255, 0), alpha=0.5):
  """Overlay a binary mask on an image with transparency."""
  overlay = image.copy()

  # Create a 3-channel version of mask
  mask_3c = np.stack([mask]*3, axis=-1).astype(np.uint8)

  # Color layer
  color_layer = np.zeros_like(image)
  color_layer[:] = color

  # Apply color where mask==1
  overlay = np.where(mask_3c == 1, color_layer, image)

  # Blend
  output = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
  return output

device = "cuda" if torch.cuda.is_available() else "cpu"
model = Sam2VideoModel.from_pretrained("facebook/sam2.1-hiera-large").to(device, dtype=torch.bfloat16)
processor = Sam2VideoProcessor.from_pretrained("facebook/sam2.1-hiera-large")


from transformers.video_utils import load_video
# video_url = "https://huggingface.co/datasets/hf-internal-testing/sam2-fixtures/resolve/main/bedroom.mp4"
video_url = "/home/anyone/Documents/masters/tenticle/videos/segment_training/211222063916.mp4"
video_frames, _ = load_video(video_url)
video_frames = video_frames[::5]
print(video_frames.shape)

# Initialize video inference session
inference_session = processor.init_video_session(
  video=video_frames,
  inference_device=device,
  dtype=torch.bfloat16,
)

# Add click on first frame to select object
frame_idx = 0
ann_obj_id = 1
input_boxes = [
  [525, 133, 724, 553],   # object 1
]
labels = [1]

processor.add_inputs_to_inference_session(
  inference_session=inference_session,
  frame_idx=frame_idx,
  obj_ids=labels,
  input_boxes=[input_boxes]  # <- IMPORTANT nesting
)

with torch.no_grad():
  outputs = model(
    inference_session=inference_session,
    frame_idx=frame_idx,
  )

video_res_masks = processor.post_process_masks(
  [outputs.pred_masks],
  original_sizes=[[inference_session.video_height, inference_session.video_width]],
  binarize=False,
)[0]

tracked_masks = {}
for out in model.propagate_in_video_iterator(inference_session):
  masks = processor.post_process_masks(
    [out.pred_masks],
    original_sizes=[[inference_session.video_height, inference_session.video_width]],
    binarize=False,
  )[0]

  mask = masks.to(dtype=torch.float32)
  # Now safe to convert to numpy
  mask = mask.cpu().numpy()
  # Make binary if needed
  mask = (mask > 0.5).astype(np.uint8)
  tracked_masks[out.frame_idx] = mask[0][0]

for key, value in tracked_masks.items():
  frame1_img = video_frames[key].copy()
  
  overlayed = overlay_mask(frame1_img, value, color=(0, 0, 255), alpha=0.4)

  skeleton, distance = medial_axis(value, return_distance=True)
  
  overlayed[skeleton] = [255, 0, 0]
  cv2.imshow("mask frame", overlayed)
  cv2.waitKey(0)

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