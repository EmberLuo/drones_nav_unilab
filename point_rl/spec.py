"""Layout shared by environment, rollout storage and policy."""

AZIMUTH_BINS, ELEVATION_BINS = 80, 40
LIDAR_DIM = AZIMUTH_BINS * ELEVATION_BINS
HISTORY_LEN = 5
CONTROL_MODE = "velocity"
ACTION_DIM = 3
# Direction, velocity, relative quaternion, altitude, previous command (padded),
# four horizontal boundary ranges and displacement to the goal.
STATE_DIM = 2 + 3 + 4 + 1 + 4 + 4 + 3
FRAME_DIM = STATE_DIM + LIDAR_DIM
HISTORY_DIM = FRAME_DIM + 1  # validity bit
