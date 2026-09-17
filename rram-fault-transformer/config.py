"""Central configuration for the RRAM fault distribution transformer project.

All hyperparameters live here so experiments stay reproducible and the
data-generation probability model can be tuned without touching code.
"""

from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# Crossbar parameters
# --------------------------------------------------------------------------
CROSSBAR_ROWS = 16  # start small, scale to 32/64 later
CROSSBAR_COLS = 16
NUM_LEVELS = 4  # q=4 (2-bit MLC)

# --------------------------------------------------------------------------
# Fault types
# --------------------------------------------------------------------------
# Index 0 is reserved for "no fault" — this is also the model's padding/
# majority class, so keep it first for the class-weighting logic in
# training/losses.py.
FAULT_TYPES = [
    "none",
    "SA0",
    "SA1",
    "SA2",
    "SA3",
    "SW_slow",
    "SW_fast",
    "Deep0",
    "Deep3",
    "Coupling",
]
NUM_FAULT_TYPES = len(FAULT_TYPES)
FAULT_TYPE_TO_IDX = {name: i for i, name in enumerate(FAULT_TYPES)}

# --------------------------------------------------------------------------
# Fault family mixture proportions (rough literature-informed estimates —
# TUNE THESE when more domain guidance is available). Must sum to 1.0
# within each family group; see data/fault_models.py for how they're used.
# --------------------------------------------------------------------------
FAULT_FAMILY_WEIGHTS = {
    "SA": 0.45,        # stuck-at faults: most common in fabrication
    "SW": 0.25,        # slow-write faults
    "Deep": 0.12,      # deep-0 / deep-(q-1) faults
    "FW": 0.08,        # fast-write faults: rare
    "Coupling": 0.10,  # coupling/bridge faults
}

# Within the SA family, relative weight of SA0 vs SA1/SA2/SA3 (SA0 = hard
# short to ground, generally more common than the open-defect SA-L variants).
SA_LEVEL_WEIGHTS = {0: 0.5, 1: 0.2, 2: 0.15, 3: 0.15}

# --------------------------------------------------------------------------
# Physical defect parameters
# --------------------------------------------------------------------------
DEFECT_RATE_RANGE = (0.01, 0.20)   # fraction of cells that are defective
PARAM_VAR_RANGE = (0.0, 0.10)      # length / area / doping variation magnitude
BRIDGE_PROB_RANGE = (0.0, 0.10)    # probability of a bridge defect per adjacent pair

# --------------------------------------------------------------------------
# Spatial clustering model
# --------------------------------------------------------------------------
# Defects cluster spatially (fabrication non-uniformity) rather than being
# i.i.d. per cell. Modeled as a mixture of 2D Gaussians over the crossbar
# whose peaks bias the per-cell defect probability.
NUM_DEFECT_CLUSTERS_RANGE = (1, 4)     # number of Gaussian "hotspots" per sample
CLUSTER_SIGMA_RANGE = (1.5, 5.0)       # spread of each cluster, in cells
CLUSTER_MIX_WEIGHT = 0.7               # weight given to clustered vs uniform component
EDGE_DEFECT_MULTIPLIER = 1.3           # edge/corner cells are more defect-prone

# --------------------------------------------------------------------------
# Data generation
# --------------------------------------------------------------------------
NUM_SAMPLES = 50000
TRAIN_VAL_TEST_SPLIT = (0.8, 0.1, 0.1)
RANDOM_SEED = 42

# --------------------------------------------------------------------------
# Wafer-map pretraining stage (MixedWM38 -> outputs/wafer_pretrain.pkl)
# --------------------------------------------------------------------------
# A separate 3-class vocabulary from FAULT_TYPES above: the wafer stage
# teaches spatial defect structure, not RRAM fault taxonomy. `no-cell` is the
# off-disc boundary — it stays in the model INPUT as context but is masked out
# of the loss (WAFER_IGNORE_INDEX) so the model never learns to draw the disc.
WAFER_CLASSES = {"no-cell": 0, "healthy": 1, "faulty": 2}
WAFER_NUM_CLASSES = len(WAFER_CLASSES)
WAFER_IGNORE_INDEX = WAFER_CLASSES["no-cell"]
WAFER_HEALTHY_IDX = WAFER_CLASSES["healthy"]

WAFER_SIZE = 32  # see CLAUDECODE_WAFER_PREPROCESSING.md: 16x16 destroys edge rings
WAFER_COND_KEYS = ["defect_rate", "clustering_strength", "sa1_ratio"]
WAFER_NUM_COND_PARAMS = len(WAFER_COND_KEYS)

# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 4
DROPOUT = 0.1
MAX_SEQ_LEN = CROSSBAR_ROWS * CROSSBAR_COLS  # 256 for 16x16
NUM_COND_PARAMS = 7  # [rows, cols, defect_rate, length_var, area_var, doping_var, bridge_prob]

# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
NUM_EPOCHS = 100
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 500
GRAD_CLIP_NORM = 1.0
EARLY_STOP_PATIENCE = 10

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
DATA_DIR = "data_generated"
CHECKPOINT_DIR = "checkpoints"
LOG_DIR = "runs"
