import os, json, torch
import numpy as np
from detectron2.data import detection_utils as utils
from detectron2.structures import BoxMode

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

def MergeDicts(datasets, isDepth=False):
  merged = []
  for dataset in datasets:
    merged.extend(
      CreateDict(dataset["images_path"], dataset["annotation_path"], isDepth)
    )
  return merged

def RGBDMapper(dataset_dict):
  dataset_dict = dataset_dict.copy()
  image = np.load(dataset_dict["file_name"]).astype("float32")  # H x W x 4

  dataset_dict["image"] = torch.from_numpy(image.transpose(2, 0, 1))  # C x H x W
  annos = [utils.transform_instance_annotations(obj, [], image.shape[:2]) for obj in dataset_dict.pop("annotations")]
  dataset_dict["instances"] = utils.annotations_to_instances(annos, image.shape[:2])

  return dataset_dict