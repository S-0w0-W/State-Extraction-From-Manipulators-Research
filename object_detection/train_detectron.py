import torch, detectron2, numpy as np, os, json, cv2, random
import utils.setup as utils
from pathlib import Path

from detectron2 import model_zoo
from detectron2.utils.logger import setup_logger
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.engine import DefaultPredictor, DefaultTrainer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, DatasetCatalog, detection_utils, build_detection_train_loader
from detectron2.data.datasets import register_coco_instances

OPTIONS = [
  "Train multi-finger whole",
  "Train multi-finger sections",
  "Train multi-finger keypoint axis",
]

CURR_DIR = str(Path.cwd())
WHOLE_FINGER_CONFIG_FILE = CURR_DIR + "/configs/fingers_whole/finger_whole_training_setup.json"
FINGER_SECTION_CONFIG_FILE = CURR_DIR + "/configs/finger_sections/finger_section_training_setup.json"
FINGER_KEYPOINT_CONFIG_FILE = CURR_DIR + "/configs/fingers_axis/finger_keypoint_axis_training_setup.json"
TENTACLE_SINGLE_CONFIG_FILE = "/home/anyone/Documents/masters/object_detection/configs/tentacle/finger_whole_training_setup.json"

COCO_SEG = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
COCO_KEYPOINT = "COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"
# haustorf"

class Trainer(DefaultTrainer):
  @classmethod
  def build_train_loader(cls, cfg):
    if len(cfg.MODEL.PIXEL_MEAN) == 4:
      return build_detection_train_loader(cfg, mapper = utils.RGBDMapper)
    else:
      return build_detection_train_loader(cfg)

def main():
  setup_logger()
  torch.cuda.empty_cache()
  torch.cuda.reset_peak_memory_stats()

  options = [
    "Whole finger",
    "Finger segment",
    "Finger segment keypoints",
    "tentacle single segment"
  ]
  display_message = "Select training type:\n"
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

  config_dir = ""
  pre_trained_model = ""
  match num:
    case 1:
      config_dir = WHOLE_FINGER_CONFIG_FILE
      pre_trained_model = COCO_SEG
    case 2:
      config_dir = FINGER_SECTION_CONFIG_FILE
      pre_trained_model = COCO_SEG
    case 3:
      config_dir = FINGER_KEYPOINT_CONFIG_FILE
      pre_trained_model = COCO_KEYPOINT
    case 4:
      config_dir = TENTACLE_SINGLE_CONFIG_FILE
      pre_trained_model = COCO_SEG
  
  with open(config_dir) as json_file:
    training_config = json.load(json_file)
    print(training_config)

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(pre_trained_model))
    cfg.merge_from_file(training_config["config"])
  
    output_path =  os.path.join(CURR_DIR, "outputs", training_config["name"])
    os.makedirs(output_path, exist_ok=True)
    cfg.OUTPUT_DIR = output_path

    is_depth = len(cfg.MODEL.PIXEL_MEAN) == 4

    dataset_names = []
    for dataset in training_config["datasets"]:
      dataset_names.append(dataset["name"])
    merged_name = "+".join(dataset_names)

    DatasetCatalog.register(merged_name, lambda: utils.MergeDicts(training_config["datasets"], is_depth, isSam2=True))
    if "keypoint_names" in training_config.keys():
      MetadataCatalog.get(merged_name).keypoint_names = training_config["keypoint_names"]
      MetadataCatalog.get(merged_name).keypoint_flip_map = [tuple(training_config["keypoint_flip_map"])]
      MetadataCatalog.get(merged_name).thing_classes = ["bot", "mid", "top"]
    cfg.DATASETS.TRAIN = (merged_name,)

    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()

if __name__ == '__main__':
  main()