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
]

CURR_DIR = str(Path.cwd())
WHOLE_FINGER_CONFIG_FILE = CURR_DIR + "/configs/fingers_whole/finger_whole_training_setup.json"
FINGER_SECTION_CONFIG_FILE = CURR_DIR + "/configs/finger_sections/finger_section_training_setup.json"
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

  display_message = "Select process to run:\n"
  for index, option in enumerate(OPTIONS):
    display_message += f"[{index+1}] " + option + '\n'
  print(display_message)
  num = 1
  try:
    num = int(input(f"Enter option (1-{len(OPTIONS)}): "))
    if not (num > 0 and num <= len(OPTIONS)):
      print('error: only listed values will be accepted')
      return
  except ValueError:
    print('invalid input')
    return
  
  config_dir = ""
  match num:
    case 1:
      config_dir = WHOLE_FINGER_CONFIG_FILE
    case 2:
      config_dir = FINGER_SECTION_CONFIG_FILE
  
  with open(config_dir) as json_file:
    training_config = json.load(json_file)

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.merge_from_file(training_config["config"])
  
    output_path =  os.path.join(CURR_DIR, "outputs", training_config["name"])
    os.makedirs(output_path, exist_ok=True)
    cfg.OUTPUT_DIR = output_path

    is_depth = len(cfg.MODEL.PIXEL_MEAN) == 4

    datasets = []
    for dataset in training_config["datasets"]:
      datasetName = dataset["name"]
      DatasetCatalog.register(datasetName, lambda: utils.CreateDict(dataset["images_path"], dataset["annotation_path"], is_depth))
      datasets.append(datasetName)
    cfg.DATASETS.TRAIN = tuple(datasets)

    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()

if __name__ == '__main__':
  main()