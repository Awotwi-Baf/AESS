"""
Scalability test variant of config_regression.py: 6 FL clients instead of
the framework's default 3, same wp5 mission split finer (so each client has
roughly HALF the already-small per-client window count of the 3-client
baseline -- a harder data-efficiency test, not an easier one). Everything
else (model architecture, window size, learning rate) is identical to
config_regression.py so the comparison isolates client count.

Uses its own checkpoint dir (checkpoints_scale6/) and port (5545) so this
run cannot collide with or overwrite the primary 3-client checkpoint that
the rest of the solution depends on.
"""
import os

MODEL_PATH = "models.lstm_model"
MODEL_CLASS = "LSTMModel"
MODEL_CONFIG = {"hidden_size": 64, "num_layers": 2, "dropout": 0.2}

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

WINDOW_SIZE = 50
OVERLAP = 25
WINDOWS_PER_ROUND = 10

SERVER_HOST = "localhost"
SERVER_PORT = 5545          # different from the 3-client run's 5544
NUM_CLIENTS = 6
MIN_CLIENTS = 4

AGGREGATION_STRATEGY = "fedavg"
LEARNING_RATE = 0.001
BATCH_SIZE = 32

_FL_TS_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(_FL_TS_DIR, "checkpoints_scale6")   # isolated from the primary checkpoint
PLOT_DIR = os.path.join(_FL_TS_DIR, "plots_scale6")

INPUT_SIZE = len(GPS_FEATURES) + len(IMU_FEATURES)
MODEL_CONFIG["input_size"] = INPUT_SIZE
MODEL_CONFIG["output_size"] = INPUT_SIZE


def print_config() -> None:
    print(f"6-CLIENT SCALABILITY VARIANT -- NUM_CLIENTS={NUM_CLIENTS}, MIN_CLIENTS={MIN_CLIENTS}, "
          f"port={SERVER_PORT}, checkpoints -> {CHECKPOINT_DIR}")
