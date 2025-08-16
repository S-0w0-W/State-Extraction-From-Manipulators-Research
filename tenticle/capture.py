import logging

logging.basicConfig(level=logging.INFO)
import pydantic
import numpy as np
import time
import random

from pathlib import Path

file_path = Path(__file__).parent.resolve()

import time

from cares_lib.dynamixel.Gripper import Gripper, GripperError
from cares_lib.dynamixel.gripper_configuration import GripperConfig

def GetRandTentaclePoses(Gripper, min_offset = 0):
  lower_ranges = Gripper.min_values
  upper_ranges = np.maximum(np.array(Gripper.max_values) - min_offset, lower_ranges)

  # make a (n,) array same size as number of servos of values within each ones min and max range
  unique_numbers = np.array([
    np.random.randint(low, high)
    for low, high in zip(lower_ranges, upper_ranges)
  ])

  # select one of servos to be home position so the tentacle strings dont conflict
  rand_off_servo = random.randint(0, len(upper_ranges)-1)
  unique_numbers[rand_off_servo] = Gripper.home_sequence[0][rand_off_servo]

  return tuple(unique_numbers)

def main(gripper_config):
  gripper = Gripper(gripper_config)

  logging.info("Pinging Gripper to find all servos")
  gripper.ping()

  logging.info("Moving the Gripper to a home position")
  gripper.home()

  # a loop to move the tentacle to random positions
  LOOP_NUM = 10
  for i in range(LOOP_NUM):
    print(f"move: {i}")
    gripper.move(GetRandTentaclePoses(gripper, 1000))

  logging.info("Moving the Gripper to a home position")
  gripper.home()
  logging.info("Closing the Gripper")
  gripper.close()


if __name__ == "__main__":

    config = pydantic.parse_file_as(
      path="/home/anyone/Documents/masters/tenticle/tentacle_configs/gripper_config.json",
      type_=GripperConfig,
    )
    logging.info(f"Config: {config}")
    main(config)
