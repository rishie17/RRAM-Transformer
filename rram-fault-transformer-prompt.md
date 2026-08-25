# RRAM Fault Distribution Transformer Model — Project Setup

## Context

I'm an undergrad researcher working on RRAM-based neural computing systems. My lab has a fault-tolerant framework (published in IEEE TCAS-II) that was previously tested with **random** fault distributions. My task is to build a **transformer model** that generates **realistic** fault distributions for RRAM crossbar arrays, based on physical defect models from the literature.

The generated fault distributions will be used to exhaustively test the fault-tolerance algorithm.

## Domain Knowledge (RRAM Fault Types)

Based on published memristor fault models (Kannan et al., IEEE TCAD 2015), the fault types in a multilevel (4-level, q=4) RRAM crossbar are:

### Cell-level faults:
1. **Stuck-at-0 (SA0)**: Short to ground. Cell always reads logic 0 regardless of writes.
2. **Stuck-at-L (SA1, SA2, SA3)**: Open defect in series. Cell stuck at logic level L (1, 2, or 3).
3. **Slow-write (SW)**: Physical cause = increased length or doping deficiency (±10% variation). Write pulse too short to reach target state. Subtypes: SW3-1, SW2-0, SW0-1, SW0-2, SW1-2.
4. **Fast-write (FW)**: Physical cause = decreased length or excess doping. Write overshoots target state. Subtype: FW0-1.
5. **Deep-0 fault**: Length increase or area decrease shifts resistance range up. Cell enters state beyond Roff. Needs special sequence {w0, w0, w1} to sensitize.
6. **Deep-(q-1) fault (Deep-3)**: Length decrease or area increase shifts resistance range down. Cell enters state below Ron. Needs {w3, w3, w2} to sensitize.

### Structure-level faults:
7. **Coupling fault**: Resistive bridge between adjacent rows/columns. Writing to one cell (aggressor) causes unintended transition in adjacent cell (victim).

### Physical defect parameters that cause these faults:
- Variation in memristor length (ΔL): up to ±10%
- Variation in cross-sectional area (ΔA): up to ±10%
- Variation in doping concentration: up to ±10%
- Open defects (broken/missing metal wires): modeled as series resistance Ropen
- Short defects (extra metal lines): modeled as parallel resistance Rshort
- Bridge defects between adjacent rows/columns: Rsc, Rsr

### Fault distribution for the crossbar:
- A fault distribution is represented as F[n][i][j] for an N-layer neural network mapped to crossbars
- F[i][j] = 0 means stuck-at-0 fault at position (i,j)
- F[i][j] = 1 means stuck-at-1 fault at position (i,j)
- F[i][j] = -1 (or similar encoding) means no fault (healthy cell)
- The framework needs: fault type + fault location for each cell in the crossbar

## Project Structure

Create the following project structure:

```
rram-fault-transformer/
├── README.md
├── requirements.txt
├── config.py                    # All hyperparameters and configuration
├── data/
│   ├── __init__.py
│   ├── fault_models.py          # RRAM fault type definitions and physics
│   ├── crossbar.py              # Crossbar array representation
│   ├── generator.py             # Synthetic fault distribution generator
│   └── dataset.py               # PyTorch Dataset for training
├── model/
│   ├── __init__.py
│   ├── transformer.py           # Transformer model architecture
│   ├── embeddings.py            # Input embeddings for fault parameters
│   └── heads.py                 # Output heads (fault type + location prediction)
├── training/
│   ├── __init__.py
│   ├── trainer.py               # Training loop
│   ├── losses.py                # Custom loss functions
│   └── metrics.py               # Evaluation metrics
├── evaluation/
│   ├── __init__.py
│   ├── visualize.py             # Fault map visualization
│   ├── compare.py               # Compare generated vs random distributions
│   └── validate.py              # Validate against TCASII algorithm
├── scripts/
│   ├── generate_data.py         # Generate synthetic training data
│   ├── train.py                 # Train the transformer
│   ├── generate_faults.py       # Generate fault distributions using trained model
│   └── run_evaluation.py        # Full evaluation pipeline
└── notebooks/
    └── exploration.ipynb        # For quick experiments
```

## Task 1: Implement the Data Generation Pipeline

### `data/fault_models.py`
Define each fault type as a Python class or enum with:
- Fault name and code
- Physical cause (which parameter variation causes it)
- Defect margin range (e.g., ±10% length variation)
- Probability model: Given a defect rate and physical parameters, what's the probability of this fault type occurring?
- Use realistic probability distributions:
  - SA faults: most common in real fabrication (~40-50% of all faults)
  - SW faults: second most common (~20-30%)
  - Deep faults: less common (~10-15%)
  - FW faults: rare (~5-10%)
  - Coupling faults: depends on bridge defect density (~5-10%)
  - These are rough estimates — make them configurable

### `data/crossbar.py`
- Represent an M×N RRAM crossbar
- Each cell has: position (i,j), resistance state, fault status
- Support for multiple quantization levels (default q=4)
- Method to inject faults at specific locations
- Method to export fault distribution matrix F[i][j]

### `data/generator.py`
This is the CORE of data generation. Implement:

```python
def generate_fault_distribution(
    rows: int,           # crossbar rows (e.g., 16, 32, 64, 128)
    cols: int,           # crossbar columns
    defect_rate: float,  # overall defect rate (0.01 to 0.20)
    length_var: float,   # length variation magnitude (0 to 0.10)
    area_var: float,     # area variation magnitude (0 to 0.10)
    doping_var: float,   # doping variation magnitude (0 to 0.10)
    bridge_prob: float,  # probability of bridge defect between adjacent rows/cols
) -> FaultDistribution:
```

The generator should:
1. For each cell, sample whether a defect exists (based on defect_rate)
2. For defective cells, determine defect type based on physical parameters:
   - High length_var + positive direction → SA, SW, Deep-0 faults
   - High length_var + negative direction → FW, Deep-3 faults
   - High doping_var → SW or FW depending on direction
   - Open/short defects → SA faults
3. Model SPATIAL CORRELATION: Faults are NOT uniformly distributed
   - Cluster faults (defects tend to cluster in fabrication)
   - Use a 2D Gaussian mixture or similar spatial model
   - Edge/corner cells may have different defect rates
4. For bridge defects: check adjacent cell pairs
5. Return: fault map (M×N matrix with fault type codes) + metadata

Generate datasets of 10,000-50,000 fault distributions with varying parameters.

### `data/dataset.py`
PyTorch Dataset that:
- Input: conditioning vector [rows, cols, defect_rate, length_var, area_var, doping_var, bridge_prob] — normalized
- Target: flattened fault distribution matrix (M×N fault type codes)
- Proper train/val/test splits (80/10/10)
- Data augmentation: rotation, flipping of crossbar (faults are spatially symmetric)

## Task 2: Implement the Transformer Model

### Architecture Design

This is a **conditional generation** task:
- Input: Physical parameter vector (conditioning information)
- Output: Fault distribution map for the crossbar

**Option A — Autoregressive (like GPT):**
- Encode physical parameters as a prefix sequence
- Generate fault map cell-by-cell (row-major order)
- Each token = fault type at position (i,j)
- Pro: Can model spatial dependencies naturally
- Con: Slow generation for large crossbars

**Option B — Encoder-Decoder:**
- Encoder: processes physical parameter vector
- Decoder: generates fault map conditioned on encoder output
- Pro: More natural for this structured output
- Con: Slightly more complex

**Option C — Masked prediction (like BERT):**
- Start with random/empty fault map
- Iteratively predict fault types at masked positions
- Pro: Can refine predictions
- Con: More complex training

**Start with Option A** (autoregressive) since I already have experience building GPT-style transformers. We can try others later.

### `model/transformer.py`
```python
class FaultDistributionTransformer(nn.Module):
    """
    Conditional autoregressive transformer for fault distribution generation.
    
    Input: Physical parameters [defect_rate, length_var, area_var, doping_var, bridge_prob, rows, cols]
    Output: Sequence of fault type predictions for each cell in row-major order
    
    Architecture:
    - Parameter embedding: Linear projection of physical params → d_model
    - Positional encoding: 2D positional encoding (row, col position in crossbar)
    - Transformer decoder blocks with causal masking
    - Output head: Linear → softmax over fault types (num_fault_types + 1 for "no fault")
    """
```

Key design decisions:
- d_model: 128 or 256 (crossbar data is simpler than language)
- n_heads: 4 or 8
- n_layers: 4-6 (don't need deep — this is structured data, not language)
- Vocabulary: {no_fault, SA0, SA1, SA2, SA3, SW_slow, SW_fast, Deep0, Deep3, Coupling} = ~10 tokens
- Context length: rows × cols (e.g., 256 for 16×16, 1024 for 32×32)
- 2D positional encoding is important — cells at (0,0) and (15,15) have different fault probabilities

### `model/embeddings.py`
- Physical parameter embedding: project 7-dim conditioning vector to d_model
- 2D positional encoding for crossbar positions (row_embed + col_embed, learnable)
- Fault type embedding: learnable embedding for each fault type token

### `model/heads.py`
- Classification head: predict fault type for each cell
- Optional: predict fault severity/magnitude as auxiliary task

## Task 3: Training Pipeline

### `training/losses.py`
- Primary: Cross-entropy loss on fault type predictions
- Weight the loss: "no fault" class dominates (98% of cells at 2% defect rate), so use:
  - Focal loss, OR
  - Class-weighted cross-entropy
- Optional auxiliary losses:
  - Spatial coherence loss: penalize physically implausible fault patterns
  - Defect rate consistency: generated defect rate should match input defect_rate

### `training/trainer.py`
- Standard PyTorch training loop
- AdamW optimizer, cosine LR schedule
- Mixed precision (fp16) for speed
- Checkpointing, logging (use wandb or tensorboard)
- Early stopping on validation loss

### `training/metrics.py`
- Fault type accuracy (per-class and overall)
- Defect rate error: |predicted_defect_rate - target_defect_rate|
- Spatial distribution metrics: do generated faults cluster realistically?
- KL divergence between generated and target fault type distributions

## Task 4: Evaluation Pipeline

### `evaluation/visualize.py`
- Heatmap of fault distribution on crossbar grid
- Color-coded by fault type
- Side-by-side comparison: random vs generated vs ground truth
- Fault type distribution histograms

### `evaluation/compare.py`
- Compare model-generated distributions against:
  1. Random uniform fault injection (baseline)
  2. Physics-based synthetic distributions (from generator.py)
- Metrics: KL divergence, total variation distance, spatial correlation

### `evaluation/validate.py`
- Interface with the TCASII fault-tolerance algorithm
- Run the significant classification + remapping + transfer learning pipeline
- Measure: accuracy retention, training time, RRAM writes
- Compare results: random faults vs realistic faults
- This is the KEY result for the paper

## Configuration (`config.py`)

```python
# Crossbar parameters
CROSSBAR_ROWS = 16  # start small
CROSSBAR_COLS = 16
NUM_LEVELS = 4  # q=4 (2-bit MLC)

# Fault types
FAULT_TYPES = ['none', 'SA0', 'SA1', 'SA2', 'SA3', 
               'SW_slow', 'SW_fast', 'Deep0', 'Deep3', 'Coupling']
NUM_FAULT_TYPES = len(FAULT_TYPES)

# Data generation
NUM_SAMPLES = 50000
DEFECT_RATE_RANGE = (0.01, 0.20)
PARAM_VAR_RANGE = (0.0, 0.10)

# Model
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 4
DROPOUT = 0.1
MAX_SEQ_LEN = CROSSBAR_ROWS * CROSSBAR_COLS  # 256 for 16x16

# Training
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
NUM_EPOCHS = 100
WEIGHT_DECAY = 0.01
```

## Implementation Order

1. **First**: `data/fault_models.py` + `data/crossbar.py` + `data/generator.py`
   - Get data generation working and visually inspect fault maps
2. **Second**: `data/dataset.py` + `config.py`
   - Create training data, verify data pipeline
3. **Third**: `model/` — full transformer
   - Train on synthetic data, check it learns something
4. **Fourth**: `evaluation/` — visualization + comparison
5. **Fifth**: `evaluation/validate.py` — integration with TCASII algorithm

## Important Notes

- Use PyTorch (not TensorFlow)
- Python 3.10+
- Keep it clean and well-documented — this is going into a paper
- Add type hints everywhere
- Write docstrings explaining the physics behind each fault model
- Make the data generator deterministic (seed everything) for reproducibility
- Start with 16×16 crossbars, scale to 32×32 and 64×64 later
- The probability distributions for fault types are ESTIMATES — make them easily configurable so we can tune them when we get more domain guidance
