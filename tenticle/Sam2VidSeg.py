import torch, numpy as np, json, cv2, sys, time, math, copy, os, open3d as o3d
from collections import defaultdict
from transformers import Sam2VideoModel, Sam2VideoProcessor, Sam2Processor, Sam2Model
from skimage.morphology import medial_axis
from transformers.video_utils import load_video

sys.path.insert(0, '/home/anyone/Documents/masters')
from object_detection.utils import pixel_to_world as p2w
from object_detection.utils import helper as helpers
from object_detection.utils import alignment as alignment

class Sam2VideoSeg():
  def __init__(
    self,
    all_video_frames,
    save_path,
    first_frame_bounding_box,
    chunk_size = 100,
    pretrain_model = "facebook/sam2.1-hiera-large",
  ):
    # store paths/params only
    self.all_video_frames = all_video_frames
    self.chunk_size = chunk_size
    self.device = "cuda" if torch.cuda.is_available() else "cpu"
    self.pretrain_model = pretrain_model
    self.first_frame_bounding_box = first_frame_bounding_box
    self.save_file = f"{save_path}/tracked_masks.pt"

    # initialized later
    self.curr_start_index = None
    self.curr_end_index = None
    self.curr_video_frames  = None
    self.tracked_masks = {}
    
    self.model = None
    self.processor = None
    self.inference_session = None
    
  def init_frames(self):
    print(f"saved file: {self.save_file}")
    if os.path.exists(self.save_file):
      self.tracked_masks = torch.load(self.save_file, map_location="cpu")

    num_processed = len(self.tracked_masks)
    total = len(self.all_video_frames)
    print(f"Processed {num_processed}/{total} frames")
    
    self.curr_start_index = num_processed + 1
    self.curr_end_index = min(self.curr_start_index + self.chunk_size - 1, total)

    # slice frames for current chunk
    self.curr_video_frames = self.all_video_frames[self.curr_start_index:self.curr_end_index]
    # ALWAYS insert first frame at index 0 for SAM2 (it expects frame 0)
    first_frame = self.all_video_frames[0]
    self.video_frames = np.concatenate(
      (
        [first_frame],
        self.all_video_frames[self.curr_start_index:self.curr_end_index]
      ),
      axis=0
    )
    # self.video_frames = self.curr_video_frames

  def init_sam2(self):
    self.inference_session = self.processor.init_video_session(
      video=self.video_frames,
      inference_device=self.device,
      dtype=torch.bfloat16,
    )

    self.processor.add_inputs_to_inference_session(
      inference_session = self.inference_session,
      frame_idx = 0,
      obj_ids = [1],
      input_boxes = [self.first_frame_bounding_box],
    )

    with torch.no_grad():
      outputs = self.model(
        inference_session=self.inference_session,
        frame_idx=0
      )
    first_frame_mask_res = self.processor.post_process_masks(
      [outputs.pred_masks],
      original_sizes=[[self.inference_session.video_height, self.inference_session.video_width]],
      binarize=False,
    )[0]

    # mask_copy = copy.deepcopy(first_frame_mask_res)
    # mask_copy = mask_copy.to(dtype=torch.float32)
    # # Now safe to convert to numpy
    # mask_copy = mask_copy.cpu().numpy()
    # # Make binary if needed
    # mask_copy = (mask_copy > 0.5).astype(np.uint8)
    # mask_copy = mask_copy[0][0]
    # original_img = self.all_video_frames[self.curr_start_index]
    # overlayed = overlay_mask(original_img, mask_copy)
    # cv2.imshow(f"mask frame", overlayed)
    # print(f"mask frame {self.curr_start_index}")
    # cv2.waitKey(0)

    self.tracked_masks[self.curr_start_index] = first_frame_mask_res

  def propagate_through_video(self):
    total_frames = len(self.all_video_frames)
    num_loops = math.ceil(total_frames / self.chunk_size)
    print("Total loops:", num_loops)

    for loop_id in range(num_loops):
      print(f"\n=== LOOP {loop_id+1}/{num_loops} ===")
      torch.cuda.empty_cache()

      # prepare chunk
      self.init_frames()

      # init SAM2 for this chunk
      self.init_sam2()

      # iterate propagation
      for out in self.model.propagate_in_video_iterator(self.inference_session):
        local_idx = out.frame_idx  # local to chunk (starting at 0)

        # skip annotated frame
        if local_idx == 0:
            continue

        # convert to global frame index
        global_idx = self.curr_start_index + local_idx - 1

        # final frame check
        if global_idx >= total_frames:
            continue

        # postprocess mask
        mask = self.processor.post_process_masks(
            [out.pred_masks],
            original_sizes=[[self.inference_session.video_height, self.inference_session.video_width]],
            binarize=False,
        )[0].to(torch.float32).cpu()

        self.tracked_masks[global_idx] = mask

      # save after each loop
      torch.save(self.tracked_masks, self.save_file)
      print(f"Saved {len(self.tracked_masks)} masks → {self.save_file}")

  def initialize(self):
    self.model = Sam2VideoModel.from_pretrained(self.pretrain_model).to(self.device, dtype=torch.bfloat16)
    self.processor = Sam2VideoProcessor.from_pretrained(self.pretrain_model)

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