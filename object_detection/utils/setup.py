import os, json, torch, cv2
import numpy as np
from detectron2.data import detection_utils as utils
from detectron2.structures import BoxMode
from pycocotools import mask as mask_utils

def CreateDict(img_dir, annotation_json_path, isDepth = False):
  json_file = os.path.join(annotation_json_path)
  with open(json_file) as f:
    anno_file = json.load(f)

  dataset_dicts = []
  for _, img in enumerate(anno_file["images"]):
    record = {}
    filename = img["file_name"]
    if isDepth:
      filename = filename.replace(".png", ".npy")
    record["file_name"] = os.path.join(img_dir, filename)
    record["image_id"] = img["id"]
    record["height"] = img["height"]
    record["width"] = img["width"]

    annos = [a for a in anno_file["annotations"] if a["image_id"] == img["id"]]
    if len(annos) == 0: continue
    objs = []
    for anno in annos:
      obj = {
        "bbox": anno["bbox"],
        "bbox_mode": BoxMode.XYWH_ABS,
        "segmentation": anno["segmentation"],
        "category_id": anno["category_id"]-1,
      }
      if "keypoints" in anno:
        obj["keypoints"] = anno["keypoints"]
        obj["num_keypoints"] = anno.get("num_keypoints", int(len(anno["keypoints"]) / 3))
      objs.append(obj)
    record["annotations"] = objs
    dataset_dicts.append(record)
  return dataset_dicts

def CreateDictCustomSam2(img_path, annotation_path, isDepth=None):
  if not os.path.exists(annotation_path): return []
  tracked_masks = torch.load(annotation_path, map_location="cpu")
  dataset = []
  for index, mask in tracked_masks.items():
    original_img = cv2.imread(f"{img_path}/{index}.png")
    height, width, channels = original_img.shape
    record = {
      "file_name": f"{img_path}/{index}.png",
      "image_id": index,
      "height": height,
      "width": width,
      "annotations": [],
    }
    # Skip if mask is empty
    if mask.sum() == 0:
      continue
    # Calculate bbox
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
      continue
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bbox = [x0, y0, x1 - x0 + 1, y1 - y0 + 1]
    
    # Convert binary mask to RLE format
    rle = mask_utils.encode(np.asfortranarray(mask))
    rle['counts'] = rle['counts'].decode('utf-8')
    
    record["annotations"].append({
      "bbox": bbox,
      "bbox_mode": BoxMode.XYWH_ABS,
      "category_id": 0,
      "segmentation": rle,
    })
    dataset.append(record)
  return dataset

def MergeDicts(datasets, isDepth=False, isSam2 = False):
  dict_func =  CreateDictCustomSam2 if isSam2 else CreateDict
  merged = []
  for dataset in datasets:
    merged.extend(
      dict_func(dataset["images_path"], dataset["annotation_path"], isDepth)
    )
  return merged

def RGBDMapper(dataset_dict):
  dataset_dict = dataset_dict.copy()
  image = np.load(dataset_dict["file_name"]).astype("float32")  # H x W x 4

  dataset_dict["image"] = torch.from_numpy(image.transpose(2, 0, 1))  # C x H x W
  annos = [utils.transform_instance_annotations(obj, [], image.shape[:2]) for obj in dataset_dict.pop("annotations")]
  dataset_dict["instances"] = utils.annotations_to_instances(annos, image.shape[:2])

  return dataset_dict