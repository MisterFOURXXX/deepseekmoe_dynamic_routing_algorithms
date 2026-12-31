import os
import sys

import torch

from ..training_utils.config import OUTPUT_BASELINE, OUTPUT_DEEPSEEK_DYNMOE

# Fine-tuning hyperparameters
MAX_SEQ_LEN = 512
PER_DEVICE_BATCH = 32
GRAD_ACCUM = 4
LEARNING_RATE = 4.2e-5
NUM_EPOCHS_FT = 5
WARMUP_STEPS = 10
WEIGHT_DECAY = 0.1
EARLY_STOPPING_PATIENCE = 3
EARLY_STOPPING_THRESHOLD = 0.001

# Optimizer (AdamW)
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.95
ADAM_EPS = 1e-8
MAX_GRAD_NORM = 1.0

# LR schedule: x0.316 at 80% and 90% of planned steps.
SCHEDULE = "warmup_step_decay"
DECAY_FRACS = (0.80, 0.90)
DECAY_GAMMA = 0.316

world_size = torch.cuda.device_count()

# Fine-tuning starts from the baseline/DYNMoE final checkpoints.  DYNMoE's
# checkpoint is expected to be the compacted checkpoint written at the
# pretraining stage boundary.
PRETRAINED_BASELINE = OUTPUT_BASELINE + "/final"
PRETRAINED_DYNMOE_ROUTING = OUTPUT_DEEPSEEK_DYNMOE + "/final"

OUTPUT_FT_BASELINE = OUTPUT_BASELINE + "/baseline-ft"
OUTPUT_FT_DYNMOE_ROUTING = OUTPUT_DEEPSEEK_DYNMOE + "/dynmoe-routing-ft"
