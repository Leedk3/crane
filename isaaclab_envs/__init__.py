"""CRANE Isaac Lab environments for task-wise RL training.

Tasks:
  Isaac-CRANE-SpotArm-Push-v0         — single Spot pushes small cube to target
  Isaac-CRANE-SpotArm-PickPlace-v0    — Spot+Arm picks and places small cube
  Isaac-CRANE-SpotArm-CoopPush-v0     — two Spots cooperate to push heavy cube
"""

from . import coop_push, pick_place, push
