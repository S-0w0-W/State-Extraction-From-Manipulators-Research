import torch, cv2, numpy as np, json, os, math, copy, sys
from transformers.video_utils import load_video

sys.path.insert(0, '/home/anyone/Documents/masters')
from Sam2VidSeg import Sam2VideoSeg

def main():
  data = [
    {
      "serial": '211222063916',
      "bounding": [498, 373, 776, 585]
    },
    {
      "serial": '211422062075',
      "bounding": [512, 100, 797, 356]
    },
  ]
  pick = 1

  VIDEO_PATH = f"/home/anyone/Documents/masters/tenticle/videos/segment_training/{data[pick]['serial']}.mp4"
  SAVE_TENSOR_RES_PATH = f"/home/anyone/Documents/masters/tenticle/tentacle_mask_res/test/{data[pick]['serial']}"
  os.makedirs(SAVE_TENSOR_RES_PATH, exist_ok=True)

  video, _ = load_video(VIDEO_PATH)
  video = video[::5]

  first_frame = copy.deepcopy(video[0])
  cv2.rectangle(
    first_frame,
    (data[pick]['bounding'][0], data[pick]['bounding'][1]),
    (data[pick]['bounding'][2],data[pick]['bounding'][3]),
    (0, 0, 255),
    2
  )
  cv2.imshow(f"first frame bounding", first_frame)
  cv2.waitKey(0)

  sam2_obj = Sam2VideoSeg(
    video,
    SAVE_TENSOR_RES_PATH,
    [data[pick]['bounding']],
    chunk_size=50,
  )

  sam2_obj.initialize()
  sam2_obj.propagate_through_video()

if __name__ == "__main__":
  torch.cuda.empty_cache()  # releases unneeded memory
  main()