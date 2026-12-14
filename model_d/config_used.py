#Skript to setup all parameters
import torch
import os

# Dataset paths
#DATASET_PATH = "/home/sumayya/husky_real_data/combined_data"
#DATASET_PATH = "/home/sumayya/Downloads/husky_manasa"  # folder that holds rgb/, masks/, radar/, lidar/
#DATASET_PATH = "/mnt/ziegler/Datasets/TowTruck/datasets/250321_Datasets_merged"
#DATASET_PATH = "/home/sumayya/Datasets/husky_og"
DATASET_PATH = "/home/sumayya/Datasets/thesis_final/dataset"
RGB_DATASET_PATH = os.path.join(DATASET_PATH, "rgb")
DEPTH_DATASET_PATH = os.path.join(DATASET_PATH, "depth")
MASK_DATASET_PATH = os.path.join(DATASET_PATH, "masks")
RADAR_DATASET_PATH = os.path.join(DATASET_PATH, "radar")
LIDAR_DATASET_PATH = os.path.join(DATASET_PATH, "lidar")
OUTPUT_PATH = os.path.join(DATASET_PATH, "output")

# Test percentage
TEST_SPLIT = 0.15

# Training device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# determine if we will be pinning memory during data loading
PIN_MEMORY = True if DEVICE == "cuda" else False

# Input Dimensions
INPUT_IMAGE_WIDTH = 224
INPUT_IMAGE_HEIGHT = 224
RGB_AUGMENT = True
FUSION_AUGMENT = True  # Enhanced augmentations (HFlip, ColorJitter, Rotation, GaussianBlur, radar/lidar noise)
# Camera-degradation augmentation (training only, needs FUSION_AUGMENT). Without it the model never
# sees a noisy image and collapses under test.py's noise disturbance.
NOISE_AUGMENT = True
NOISE_AUGMENT_P = 0.3
NOISE_AUGMENT_MAX_STD = 150.0    # Gaussian pixel noise std on 0-255 (test.py goes up to 200)
STRONG_BLUR_AUGMENT = True
STRONG_BLUR_P = 0.2
STRONG_BLUR_MAX_SIGMA = 8.0      # Gaussian blur radius in pixels (the mild blur above stops at 2)
# Darkness / glare (training only, camera on): low light with sensor noise, and over-exposure with a
# bright blob. Each lowers the camera reliability target, so the camera-trust gate learns that a dark
# or washed-out image is less trustworthy, not only a black one. False = the runs before C.
LIGHTING_AUGMENT = True
DARKNESS_P = 0.15
DARKNESS_MIN_GAIN = 0.03         # darkest gain (image x 0.03); reliability falls (log scale) from 1 at gain 0.5 to DARKNESS_MIN_RELIABILITY here
# Reliability target at the darkest gain. 0 (run C) told the gate a dimmed image is worthless, so it
# shifted weight to the points although the dim image was still better; 0.5 keeps it half trusted.
DARKNESS_MIN_RELIABILITY = 0.5
GLARE_P = 0.15
# Whole-camera dropout: the image is blacked out (reliability 0), so the decoder must segment from
# radar / LiDAR alone. Was a fixed 10% before; black patches still follow in the next 20%.
# Used only when SENSOR_SUBSET_PROBS is None.
CAMERA_DROPOUT_P = 0.2
# Sensor subsets for training: each training sample keeps only the sensors of one subset; the
# others are switched off (camera blacked out, radar / LiDAR cloud emptied). Every sensor then
# trains alone and in every pair. Subsets with a sensor the model does not use are left out and
# the rest renormalised. Black patches (20%) and the point dropout below still apply to the sensors
# that stay on. None = the old independent camera dropout (CAMERA_DROPOUT_P).
SENSOR_SUBSET_PROBS = {
    ("camera", "radar", "lidar"): 0.40,
    ("camera", "radar"): 0.10,
    ("camera", "lidar"): 0.10,
    ("camera",): 0.10,
    ("radar", "lidar"): 0.10,
    ("radar",): 0.10,
    ("lidar",): 0.10,
}
# Share of training samples with every sensor off (black image, empty clouds) and an empty target,
# so the model predicts no floor when it gets no input instead of a guess. Taken before the
# subsets above (their shares scale by 1 - NO_INPUT_P). 0 = never (the runs before this).
NO_INPUT_P = 0.0

# Camera-trust gate in GAFN6
# "balanced": the gate scales the image content in both stages, and the output is
#             LN(points + gate * image) with both terms normalised, so LayerNorm cannot undo the gate
# "query":    previous behaviour, gate only on the stage-2 query
CAMERA_GATE_MODE = "balanced"
# RIGATING-style fusion output in GAFN6: points query the image in stage 1 (as before); in stage 2
# a learnable grid query reads the gated point tokens instead of the image patches.
# "learnable": RIGATING; "image": previous behaviour (image patches query the points)
FUSION_STAGE2_QUERY = "learnable"
# Image added back to the fusion output (camera-trust weighted). Without it the image reaches the
# decoder at that level only through the point tokens, so radar / LiDAR cannot be ignored.
# RIGATING: no skip at the low level, skip at the high level.
FUSION_IMAGE_SKIP_LL = False
FUSION_IMAGE_SKIP_HL = True

# Point-only auxiliary loss: a learnable query grid reads the radar / LiDAR tokens (no image) of the
# low-level fusion and predicts the mask from them; BCE against the mask. Trains the point encoders
# directly on every sample. Needs no calibration (the query grid learns where points land). 0 = off.
# With both radar and LiDAR, the same branch also predicts from radar tokens alone and from LiDAR
# tokens alone (before they meet), each with its own loss, so each sensor learns to stand alone.
POINT_AUX_LOSS_WEIGHT = 0.2
# False = only the radar + LiDAR prediction (no separate radar-only / LiDAR-only losses), for ablations
POINT_AUX_PER_SENSOR = True

# Projection prior in GAFN6: each radar / LiDAR token gets the input pixel it projects onto
# (calibration below), and attention between tokens and image patches is biased towards nearby
# patches (Gaussian in patch distance, learnable width starting at PROJECTION_SIGMA_PATCHES).
# With it on, LiDAR clouds are rectified to the nominal mounting with the per-period correction
# (calibration.rectify_lidar), and flips / rotations in training are applied to the points in
# the camera frame, so points and image stay aligned.
USE_PROJECTION_PRIOR = True
PROJECTION_SIGMA_PATCHES = 1.0
# Fake-calibration control: with the projection prior on, each sample's real point tokens swap
# their projected pixel positions among themselves (one fixed random order, the same in training
# and test). The bias, rectification and camera-frame flip / rotation stay; only the point ->
# pixel correspondence is wrong. False = the correct positions.
PROJECTION_PRIOR_SHUFFLE = False

# Camera calibration (used by predict.py for drawing points, see calibration.py; not used by the
# model yet). T_LIDAR_TO_CAM / T_RADAR_TO_CAM are the robot's nominal mounting (/tf_static).
# The LiDAR correction per recording period was fitted against the OAK stereo depth: median depth
# error 12.4% -> 2.2% (Dec 2025) and 5.2% -> 4.2% (Sep 2026); angles good to about +-0.5 deg,
# sideways / vertical shift to 1-3 cm. The shift along the viewing direction cannot be fitted this
# way (it absorbs stereo depth bias) and is kept at 0. The radar transform is not checked.
CAM_K = [[456.86865, 0.0, 379.27856],
         [0.0, 456.77374, 242.52258],
         [0.0, 0.0, 1.0]]
CAM_K_IMAGE_SIZE = (768, 480)            # (width, height) CAM_K belongs to; scaled to other sizes of the same view
T_LIDAR_TO_CAM = [[0., -1., 0., 0.],     # LiDAR body frame (/cloud_registered_body) -> camera optical frame
                  [0., 0., -1., -0.095],
                  [1., 0., 0., -0.03],
                  [0., 0., 0., 1.]]
# LiDAR correction per recording period, applied in the camera frame on top of T_LIDAR_TO_CAM:
# (first frame timestamp in s, rotation as xyz Euler in degrees, translation in m). A frame uses the
# last period that starts at or before its timestamp. The mounting changed between the periods.
LIDAR_CAM_CORRECTIONS = [
    (0,          (0.08, 1.54, -0.19),  (-0.001, -0.057, 0.0)),   # Dec 2025 (husky_og, husky_manasa)
    (1780000000, (-0.20, 0.09, -0.43), (-0.013, 0.010, 0.0)),    # Sep 2026 (combined_data)
]
T_RADAR_TO_CAM = [[0., -1., 0., -0.2],   # radar points are stored in base_link -> camera optical frame
                  [0., 0., -1., 0.025],
                  [1., 0., 0., -0.01],
                  [0., 0., 0., 1.]]

# Supervises the gate with the camera reliability the augmentation produced
# (1 = clean, 0 = blacked out / heavily corrupted). 0 disables it.
CAMERA_GATE_LOSS_WEIGHT = 0.1

# Learning parameters
INIT_LR = 1e-4
NUM_EPOCHS = 60
# Epochs without a val IoU improvement before training stops. None = always train NUM_EPOCHS
# (the best-val checkpoint is still the one kept), so runs are compared at equal training length.
EARLY_STOPPING_PATIENCE = 15
BATCH_SIZE =8

# Number of classes
NUM_CLASSES = 1

DATA = "HUSKY"  # Different values in different radar datsets 
# RADAR parameters
USE_RADAR = True
RADAR_PTS = 1000  # Number of used radar points
RADAR_DROPOUT = 0.2
# Keep only radar detections inside the camera's field of view (same window as the LiDAR filter)
RADAR_FOV_HORIZONTAL = (-45, 45) # (min_deg, max_deg)
RADAR_FOV_VERTICAL = (-30, 30)   # (min_deg, max_deg)
# LIDAR parameters
USE_LIDAR = True
LIDAR_PTS = 3000  # Number of used lidar points
LIDAR_DROPOUT = 0.2
# Training jitter of LiDAR / radar point positions (std in m, applied to half of the samples).
# Measured noise is ~0.02-0.03 m for LiDAR and ~0.3 m for radar close up.
LIDAR_JITTER_STD = 0.03
RADAR_JITTER_STD = 0.15
#Reduce Lidar Points to Points on the Image(OAK-D LR 82°x56° FOV)
LIDAR_FOV_HORIZONTAL = (-45, 45) # (min_deg, max_deg)
LIDAR_FOV_VERTICAL = (-30, 30)   # (min_deg, max_deg)

# Fusion parameters
LL_FUSION = True  # Whether to use low-level fusion
PATCH_SIZE = 4
#Not used so far FEAT_HL_H, FEAT_HL_W= 28, 28
FEAT_LL_H, FEAT_LL_W = 56, 56  

# Encoder/Fusion version flags
USE_RADAR_ENCODER_V2 = True  # False = V1 (2-stage), True = V2 (3-stage + transformer)
USE_GAFN_V2 = True           # False = V1 (original), True = V2 (with self-attention)
# Note: AISENS_model.py always uses radar encoder V3 and GAFN6; the two flags above
# only affect AISENS_model_new.py.

# Radar (x, y, z, rcs, v_rad) and LiDAR (x, y, z, intensity) normalisation statistics.
# None = computed automatically by train.py on the real points of the training frames (point_stats.py),
# cached in POINT_STATS_PATH and recomputed when the dataset, split or point preprocessing changes.
# They are stored in model.pth, so test.py / predict.py use the training values.
# Set a list here only to override. Applied inside the encoders to the feature copy only;
# xyz for sampling / grouping stays in metres.
RADAR_MEAN = None
RADAR_STD = None
LIDAR_MEAN = None
LIDAR_STD = None
POINT_STATS_PATH = os.path.join(DATASET_PATH, "point_stats.json")
RADAR_FEAT_CLIP = 5.0  # normalised radar features are clipped to +/- this (velocity has ambiguity outliers)
LIDAR_FEAT_CLIP = 5.0

#Output definitions
THRESHOLD = 0.5

# define the path to the output serialized model, model training
# plot, and testing image paths
MODEL_PATH = os.path.join(OUTPUT_PATH, "model.pth")
CHECKPOINT_DIR = os.path.join(OUTPUT_PATH, "checkpoints")
PLOT_PATH = os.path.join(OUTPUT_PATH, "plot.png")
# Time-block split (data_split.py): whole blocks of consecutive frames go to val / test,
# with a buffer so no training frame is a near-copy of an evaluation frame.
# The old random per-frame split is kept in test_paths.txt for the 8 Aug model only.
TEST_PATHS = os.path.join(DATASET_PATH, "test_paths_blocks.txt")
VAL_PATHS = os.path.join(DATASET_PATH, "val_paths_blocks.txt")
VAL_SPLIT = 0.15             # fraction of each recording's frames used for validation
SPLIT_BLOCK_SECONDS = 20.0   # length of a contiguous block assigned as a whole
SPLIT_BUFFER_SECONDS = 5.0   # train frames this close to a val/test frame are dropped

# Reproducibility
SEED = 42
IMG_RESULT_PATH = os.path.join(OUTPUT_PATH, "results")