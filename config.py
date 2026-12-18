"""Project settings. Every number the experiment depends on lives here, with the reason for it."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
RAW_TRACE_PATH = PROJECT_DIR / "data" / "raw" / "syfi_coding_trace.jsonl.gz"  # TraceLab v0.0.2, CC BY 4.0, never committed
RESULTS_DIR = PROJECT_DIR / "results"  # git-ignored

SEED = 4521  # one seed for the split, prompts, bootstrap and network

# ---- Served model ----
MODEL_NAME = "Qwen/Qwen3-0.6B"  # small enough for any GPU the team can borrow; 32,768-token context
CONTEXT_WINDOW = 32768  # from the model card; every serve command passes it as --max-model-len
PROMPT_ID_LIMIT = 150000  # prompt ids are drawn from [0, 150000), below the first special token (bos is 151643)
SERVER_PORT = 8000
GPU_MEMORY_UTILIZATION = 0.90  # share of GPU memory vLLM may use
WEIGHTS_GB = 1.2  # Qwen3-0.6B in bf16
KV_BYTES_PER_TOKEN = 2 * 28 * 8 * 128 * 2  # keys and values x 28 layers x 8 KV heads x head_dim 128 x 2 bytes (bf16) = 114,688

# ---- Session pool ----
TRUNCATE_SESSIONS = True  # keep the early part of a session up to its first call that does not fit; False drops the whole session

# ---- Split ----
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # by session, random with SEED

# ---- Replay run ----
MAX_WITHIN_SESSION_GAP = 60.0  # seconds; a human pause longer than this would only leave the server idle
MAX_START_GAP = 3600.0  # seconds; an idle gap between session starts is cut to an hour before rescaling
SPAN_SECONDS = 1200.0  # first-to-last session start in one run: 20 minutes
RUN_MINUTES = 22.0  # nominal: 20-minute start span plus about 2 minutes to drain; a run lasts until its last request finishes, so it can be longer
DISPERSION_BIN_SECONDS = 60.0  # bin width for the index of dispersion of session starts
MIN_DISPERSION_RATIO = 2.0  # the original arm should be at least this much more clumped than the uniform arm

# ---- Window length ----
WINDOW_SECONDS = 30.0  # about 44 windows per 22-minute run; 500 windows of 60 s over the four configurations (two arms, two limits) would take about 33 GPU hours
TARGET_WINDOWS_PER_RUN = 44
# Rule that chose the window length: keep 30 s if, at the reference rung in the original arm,
# the median window holds at least this many scheduled requests and fewer than this share of windows are sparse.
WINDOW_CHECK_RUNGS = (30, 60, 120, 240)
WINDOW_CHECK_LENGTHS = (30.0, 60.0)
WINDOW_RULE_RUNG = 60
WINDOW_RULE_MIN_MEDIAN = 8
SPARSE_WINDOW_REQUESTS = 3  # a window with fewer scheduled requests than this counts as sparse
WINDOW_RULE_MAX_SPARSE_SHARE = 0.25

# ---- Token limits, latency targets and the pilot ----
TOKEN_LIMITS = {"small": 2048, "large": 8192}  # max_num_batched_tokens
TARGET_PERCENTILE = 90.0  # latency targets are this percentile of the pilot run at the chosen rung
TARGET_PILOT_LIMIT = "small"
TARGET_PILOT_ARM = "original"
PILOT_RUNGS = (30, 60, 120, 240)  # sessions per 10-minute pilot run; 480 is gone because its 960-session stretches never fit the splits
SUGGESTED_KV_FRACTIONS = (0.5, 1.0, 2.0, 4.0)  # the capacity check suggests rungs whose KV demand is about these multiples of capacity
MAX_SUGGESTED_RUNG = 240
RUNG_ROUNDING = 10  # suggested rungs are rounded to the nearest 10 sessions
PILOT_SPAN_SECONDS = 600.0
PILOT_MAX_FAILED = 0.02  # rungs with more failed requests than this are skipped
PILOT_FIRST_TOKEN_CEILING = 30.0  # seconds; the default operating point is the highest rung whose small-limit P90 first-token latency is below this
KV_USAGE_SATURATED = 0.95  # footer rule: KV cache full ...
PREFIX_HIT_LOW = 0.50  # ... and prefix hits low at every rung

# ---- Repeats and GPU time ----
TRAIN_STRETCHES = 3  # a repeat is a different stretch of sessions, not a re-run
VALIDATION_STRETCHES = 1
TEST_STRETCHES = 3
TIER_A_TRAIN, TIER_A_VALIDATION, TIER_A_TEST = 2, 1, 2  # tier B adds the third train and third test stretch
SERVER_RESTART_MINUTES = 3.0  # model load time, an assumption to check on the GPU machine
PILOT_RUN_MINUTES = 10.0

# ---- Models ----
RIDGE_PENALTIES = tuple(10.0 ** (k / 2) for k in range(-6, 7))  # logspace(-3, 3, 13) written out
PATIENCE = 5
MAX_EPOCHS = 100
HIDDEN_SIZES = (32, 16)  # defaults when no grid is run; the grid below overrides them
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
GRID_HIDDEN_SIZES = ((16,), (32, 16), (64, 32), (64, 32, 16))
GRID_LEARNING_RATES = (1e-3, 3e-3, 1e-2)
GRID_BATCH_SIZES = (16, 32, 64)
FINAL_SEEDS = (4521, 4522, 4523, 4524, 4525)  # the winning setting is retrained with each

# ---- Evaluation ----
BLOCK_LENGTH = 5  # windows per bootstrap block: long enough to keep correlated neighbours together, short enough for many blocks per run (chosen, not tuned)
BOOTSTRAP_RESAMPLES = 2000
CONFIDENCE_LEVEL = 0.95
