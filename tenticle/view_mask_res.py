import cv2, os, numpy as np, matplotlib.pyplot as plt, torch, json, math, copy
from skimage.morphology import medial_axis
from pycocotools import mask as mask_utils
import networkx as nx

def overlay_mask(image, mask, color=(0, 255, 0), alpha=0.5):
  """Overlay a binary mask on an image with transparency."""
  overlay = copy.deepcopy(image)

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

def skeleton_to_graph(skel):
  G = nx.Graph()
  h, w = skel.shape

  for y in range(h):
    for x in range(w):
      if not skel[y, x]:
        continue

      for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
          if dy == 0 and dx == 0:
            continue
          yy, xx = y + dy, x + dx
          if 0 <= yy < h and 0 <= xx < w and skel[yy, xx]:
            G.add_edge((y,x), (yy,xx))
  return G

def main():
  options = [
    "view saved masks",
    "test longest path",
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
      SERIAL = '211422062075'
      # SERIAL = '211222063916'
      
      data_path = f"/home/anyone/Documents/masters/tenticle/tentacle_mask_res/test/{SERIAL}"
      file_path = f"{data_path}/tracked_masks.pt"
      if os.path.exists(file_path):
        tracked_masks = torch.load(file_path, map_location="cpu")
      else:
        tracked_masks = {}

      for index, mask in tracked_masks.items():
        original_img = cv2.imread(f"{data_path}/{index}.png")
        overlayed = overlay_mask(original_img, mask)
        
        # get medial skeleton
        skeleton, distance = medial_axis(mask, return_distance=True)
        
        overlayed[skeleton] = [255, 0, 0]
        cv2.imshow(f"mask frame", overlayed)
        print(f"mask frame {index}")
        cv2.waitKey(0)
    case 2:
      SERIAL = '211422062075'
      # SERIAL = '211222063916'
      
      data_path = f"/home/anyone/Documents/masters/tenticle/tentacle_mask_res/{SERIAL}"
      file_path = f"{data_path}/tracked_masks.pt"
      if os.path.exists(file_path):
        tracked_masks = torch.load(file_path, map_location="cpu")
      else:
        tracked_masks = {}

      for index, mask in tracked_masks.items():
        original_img = cv2.imread(f"{data_path}/{index}.png")
        height, width, channels = original_img.shape
        
        # mask = mask[140:, :]
        # original_img = original_img[140:, :]
        overlayed = overlay_mask(original_img, mask)
        
        # get medial skeleton
        skeleton, distance = medial_axis(mask, return_distance=True)
        G = skeleton_to_graph(skeleton)

        # 1st BFS
        nodeA = list(G.nodes)[0]
        lengths = nx.single_source_dijkstra_path_length(G, nodeA)
        nodeB = max(lengths, key=lengths.get)

        # 2nd BFS
        lengths2, paths2 = nx.single_source_dijkstra(G, nodeB)
        nodeC = max(lengths2, key=lengths2.get)
        longest_path = paths2[nodeC]     # list of (y,x) pixels
        longest_path = np.array(longest_path)

        print(f"skeleton shape: {skeleton.shape}")
        print(f"longest_path shape: {longest_path.shape}")
        
        overlayed[skeleton] = [255, 0, 0]
        overlayed[longest_path[:, 0], longest_path[:, 1]] = [0, 255, 0]
        cv2.imshow(f"mask frame", overlayed)
        print(f"mask frame {index}")
        cv2.waitKey(0)
      
if __name__ == "__main__":
  torch.cuda.empty_cache()  # releases unneeded memory
  main()