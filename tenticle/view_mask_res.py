import cv2, os, numpy as np, matplotlib.pyplot as plt, torch, json, math, copy
from skimage.morphology import medial_axis
from transformers.video_utils import load_video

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

def main():
  options = [
    "view saved masks",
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
      # SERIAL = '211422062075'
      SERIAL = '211222063916'
      VIDEO_PATH = f"/home/anyone/Documents/masters/tenticle/videos/segment_training/{SERIAL}.mp4"
      # save result every n frames 
      CHUNK_SIZE = 100

      file_path = f"/home/anyone/Documents/masters/tenticle/tentacle_mask_res/{SERIAL}/tracked_masks.pt"
      if os.path.exists(file_path):
        tracked_masks = torch.load(file_path, map_location="cpu")
      else:
        tracked_masks = {}
      print(tracked_masks.keys())

      all_video_frames, _ = load_video(VIDEO_PATH)
      all_video_frames = all_video_frames[::5]
      for index, mask in tracked_masks.items():
        mask_copy = copy.deepcopy(mask)

        mask_copy = mask_copy.to(dtype=torch.float32)
        # Now safe to convert to numpy
        mask_copy = mask_copy.cpu().numpy()
        # Make binary if needed
        mask_copy = (mask_copy > 0.5).astype(np.uint8)
        mask_copy = mask_copy[0][0]

        original_img = all_video_frames[index]
        overlayed = overlay_mask(original_img, mask_copy)
        
        # get medial skeleton
        skeleton, distance = medial_axis(mask_copy, return_distance=True)
        
        overlayed[skeleton] = [255, 0, 0]
        cv2.imshow(f"mask frame", overlayed)
        print(f"mask frame {index}")
        cv2.waitKey(0)

if __name__ == "__main__":
  torch.cuda.empty_cache()  # releases unneeded memory
  main()