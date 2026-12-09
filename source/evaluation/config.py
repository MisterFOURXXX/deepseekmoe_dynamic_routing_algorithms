import os
from ..fine_tuning_utils import (
    OUTPUT_FT_BASELINE,
    OUTPUT_FT_DYNMOE_ROUTING,
)
from ..data_preprocessing import DATASET_ROOT

MAX_SEQ_LEN   = 384
MINIPILE_PATH = os.path.join(DATASET_ROOT, "minipile")

EVAL_PARAMS = {
    "max_seq_len":        MAX_SEQ_LEN,
    "eval_batch_size":    8,

    # Quick-test subsetting. 1.0 / None keeps the full MiniPile test split.
    "eval_sample_ratio":  1.0,
    "eval_max_samples":   None,

    # Pile-style language-modelling metrics.
    "report_bpb":         True,
    "paper_flops_tokens": (2048, 4096),

    # Optional autoregressive hardware micro-benchmark (off by default). Plain greedy decoding, matching the DeepSeekMoE paper's decode-based tasks.
    "enable_generation_benchmark": False,
    "gen_benchmark_samples":       64,
    "gen_prefix_len":              128,
    "gen_max_new_tokens":          128,
    "gen_min_new_tokens":          1,
    "gen_warmup_batches":          1,
    "repetition_penalty":          1.0,
    "temperature":                 0.0,
    "num_beams":                   1,
    "do_sample":                   False,
}

FINAL_FT_BASELINE       = os.path.join(OUTPUT_FT_BASELINE,       "final")
FINAL_FT_DYNMOE_ROUTING = os.path.join(OUTPUT_FT_DYNMOE_ROUTING, "final")