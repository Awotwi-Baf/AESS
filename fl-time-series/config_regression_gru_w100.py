"""
Configuration for Federated Learning System - GPS/IMU Regression (No Packets)
GRU, LONGER WINDOW variant.

Tests outside feedback suggestion #2: does retaining a longer temporal
history (100 samples instead of 50, same 50% overlap ratio) let the model
notice a slow drift that a 50-sample window can't? Identical to
config_regression_gru.py in every other respect -- same model class, same
data, same learning rate, same 3-client FedAvg setup -- so this is a fair,
isolated test of window length alone, same discipline as the GRU-vs-LSTM
comparison (one variable changed at a time).

Checkpoint directory is separate from both config_regression.py's and
config_regression_gru.py's, specifically so this run cannot overwrite
either existing checkpoint.
"""

import os

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

MODEL_PATH = "models.gru_model"
MODEL_CLASS = "GRUModel"

MODEL_CONFIG = {
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.2,
}

# ============================================================================
# DATA CONFIGURATION - GPS/IMU ONLY (NO PACKETS)
# ============================================================================

GPS_FILE = "data/waypoint_injection/mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv"
IMU_FILE = "data/waypoint_injection/mission_2_wp_23_attack_add_wp_5_alt_0005_imu.csv"

GPS_FEATURES = ["Lat", "Lng", "Alt", "Spd", "GCrs", "VZ"]
IMU_FEATURES = ["GyrX", "GyrY", "GyrZ", "AccX", "AccY", "AccZ"]

TIMESTAMP_COL = "TimeUS"
SAMPLING_STRATEGY = "downsample"

PACKET_FILE = None
PACKET_FEATURES = []
PACKET_TIMESTAMP_COL = "Timestamp"
LABEL_COL = "Label"
USE_LABELS = False

# ============================================================================
# WINDOW CONFIGURATION -- the one deliberate change vs config_regression_gru.py
# ============================================================================

WINDOW_SIZE = 100        # 2x the original 50 -- the variable under test
OVERLAP = 50              # same 50% overlap ratio as the original (25/50)
WINDOWS_PER_ROUND = 10

# ============================================================================
# FEDERATED LEARNING CONFIGURATION
# ============================================================================

SERVER_HOST = "localhost"
SERVER_PORT = 5546        # distinct from both other configs' ports
NUM_CLIENTS = 3
MIN_CLIENTS = 2

AGGREGATION_STRATEGY = "fedavg"

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

LEARNING_RATE = 0.001
BATCH_SIZE = 32

# ============================================================================
# PATHS -- separate checkpoint dir so this run can't clobber either existing checkpoint
# ============================================================================

_FL_TS_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(_FL_TS_DIR, "checkpoints_gru_w100")
PLOT_DIR = os.path.join(_FL_TS_DIR, "plots")

# ============================================================================
# COMPUTED PARAMETERS (Don't modify)
# ============================================================================

INPUT_SIZE = len(GPS_FEATURES) + len(IMU_FEATURES)
MODEL_CONFIG["input_size"] = INPUT_SIZE
MODEL_CONFIG["output_size"] = INPUT_SIZE


def print_config() -> None:
    print("=" * 70)
    print("FEDERATED LEARNING SYSTEM CONFIGURATION - GPS/IMU REGRESSION (GRU, WINDOW=100)")
    print("=" * 70)
    print("\nMODEL:")
    print(f"  Model: {MODEL_PATH}.{MODEL_CLASS}")
    print(f"  Hidden Size: {MODEL_CONFIG['hidden_size']}")
    print(f"  Num Layers: {MODEL_CONFIG['num_layers']}")
    print(f"  Input Size: {INPUT_SIZE} features")
    print(f"  Output Size: {MODEL_CONFIG['output_size']} (regression)")
    print("\nWINDOW:")
    print(f"  Window Size: {WINDOW_SIZE}")
    print(f"  Overlap: {OVERLAP}")
    print(f"  Windows per Round: {WINDOWS_PER_ROUND}")
    print("\nFEDERATED LEARNING:")
    print(f"  Server: {SERVER_HOST}:{SERVER_PORT}")
    print(f"  Clients: {NUM_CLIENTS}")
    print("\nOUTPUT:")
    print(f"  Checkpoints: {CHECKPOINT_DIR}/")
    print("=" * 70)
