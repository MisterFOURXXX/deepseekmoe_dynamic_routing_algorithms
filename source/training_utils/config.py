import os

import torch

# Dataset / preprocessing
MAX_SEQ_LEN = 512
MINORITY_CONFIDENCE = 0.99
MINORITY_MARGIN_ERROR = 0.0130

# Training hyperparameters from DeepSeekMoE paper §4.1.3
PER_DEVICE_BATCH = 32
GRAD_ACCUM = 4
LEARNING_RATE = 4.2e-4
NUM_EPOCHS = 2
WARMUP_STEPS = 150
WEIGHT_DECAY = 0.1
EARLY_STOPPING_PATIENCE = 1
EARLY_STOPPING_THRESHOLD = 0.001

# AdamW DeepSeekMoE paper §4.1.3
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.95
ADAM_EPS = 1e-8
MAX_GRAD_NORM = 1.0

# LR schedule DeepSeekMoE paper §4.1.3
SCHEDULE = "warmup_step_decay"
DECAY_FRACS = (0.80, 0.90)
DECAY_GAMMA = 0.316

# Runtime.  Do NOT set CUDA_VISIBLE_DEVICES here: DeepSpeed/accelerate owns
# rank-to-GPU assignment.
world_size = torch.cuda.device_count()

_ROOT = os.environ.get(
    "DEEPSEEK_RUN_ROOT",
    "/workspace/deepseekmoe_dynamic_routing_algorithms/checkpoints",
)
OUTPUT_BASELINE = os.environ.get("OUTPUT_BASELINE", os.path.join(_ROOT, "baseline"))
OUTPUT_DEEPSEEK_DYNMOE = os.environ.get(
    "OUTPUT_DEEPSEEK_DYNMOE", os.path.join(_ROOT, "dynmoe_routing")
)
