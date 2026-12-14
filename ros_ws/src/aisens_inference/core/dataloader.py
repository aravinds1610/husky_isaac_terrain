import math
import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageFilter
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from config import *
import calibration

def simulate_radar_false_detections(num_points, 
                                    x_range=(0, 60),    # Vorwärtsbereich 0–60m
                                    y_range=(-10, 10),  # Querbereich -10m bis 10m
                                    z_range=(-1, 3),    # Höhe -1 bis 3m
                                    amp_range=(0, 20),   # Amplitude 0–1 (anpassen falls dB)
                                    doppler_range=(-20, 20)  # Relativgeschwindigkeit
                                   ):
    # x, y, z, amplitude, doppler
    x = np.random.uniform(*x_range, size=num_points)
    y = np.random.uniform(*y_range, size=num_points)
    z = np.random.uniform(*z_range, size=num_points)
    amp = np.random.uniform(*amp_range, size=num_points)
    doppler = np.random.uniform(*doppler_range, size=num_points)
    
    radar_np = np.stack([x, y, z, amp, doppler], axis=0)
    return radar_np.astype(np.float32)

def fov_mask(xyz: np.ndarray, fov_horizontal=None, fov_vertical=None):
    """True for points inside the azimuth / elevation window (degrees). xyz: (N, 3), x forward."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    mask = np.ones(xyz.shape[0], dtype=bool)
    if fov_horizontal is not None:
        azimuth = np.degrees(np.arctan2(y, x))
        mask &= (azimuth >= fov_horizontal[0]) & (azimuth <= fov_horizontal[1])
    if fov_vertical is not None:
        elevation = np.degrees(np.arctan2(z, np.sqrt(x**2 + y**2)))
        mask &= (elevation >= fov_vertical[0]) & (elevation <= fov_vertical[1])
    return mask

# Husky radar .npy layout (19 columns, order of the ROS PointField list of
# /off_highway_premium_radar_driver/locations, see core/00_Processing/Radar/Radar_Header.yaml):
#   0 x, 1 y, 2 z, 3 radial_distance, 4 radial_velocity, 5 azimuth_angle, 6 elevation_angle,
#   7 radar_cross_section, 8 signal_noise_ratio, 9-16 variances / probabilities,
#   17 measurement_status, 18 idx_azimuth_ambiguity_peer
# Model input channels: x, y, z, rcs, v_rad (same order as TOWTRUCK and RADAR_MEAN / RADAR_STD)
HUSKY_RADAR_COLUMNS = [0, 1, 2, 7, 4]
HUSKY_RADAR_SNR_COLUMN = 8

def create_radar_np_array(pointcloud: np.ndarray, num_points: int,
                          fov_horizontal=RADAR_FOV_HORIZONTAL, fov_vertical=RADAR_FOV_VERTICAL):
    """
    Keeps up to num_points detections from a raw radar point cloud, handles different DATA formats.
    HUSKY: points outside the camera field of view are removed and the strongest (highest SNR)
    detections are kept first.
    Returns np array of shape [C, num_points], channels x, y, z, rcs, v_rad, zero-padded.
    """
    # Initialize and Select fields
    if DATA == "TOWTRUCK":
        C = 5 # x,y,z,rcs,v_rad returned data
        data = pointcloud[:, [0,1,2,4,7,8]]  # x(0),y(1),z(2),v_rad(4),rcs(7),snr(8)
        data = data[data[:, 5].argsort()[::-1]] # Sort by SNR(5 Element in new array) by descending order
        data = data[:, [0,1,2,3,4]]  # Keep x,y,z,rcs,v_rad
    elif DATA == "OHW":
        C = 4 # x,y,z,rcs
        data = pointcloud
    elif DATA == "ZOD":
        C = 5 # x,y,z,rcs,v_rad | ZOD: Amplitude statt RCS
        data = pointcloud
    elif DATA == "HUSKY":
        C = 5
        pointcloud = pointcloud[~np.isnan(pointcloud[:, HUSKY_RADAR_COLUMNS + [HUSKY_RADAR_SNR_COLUMN]]).any(axis=1)]
        # Same field of view as the camera (and the LiDAR filter)
        pointcloud = pointcloud[fov_mask(pointcloud[:, :3], fov_horizontal, fov_vertical)]
        # Strongest detections first, so truncation to num_points drops the weakest
        pointcloud = pointcloud[pointcloud[:, HUSKY_RADAR_SNR_COLUMN].argsort()[::-1]]
        data = pointcloud[:, HUSKY_RADAR_COLUMNS]  # x, y, z, rcs, v_rad
    else:
        raise ValueError(f"Unsupported DATA type: {DATA}")

    radar_np = np.zeros((C, num_points), dtype=np.float32)
    #radar_np = simulate_radar_false_detections(num_points)
    #print(f"Radar shape: {data.shape}")
    # Remove NaNs
    data = data[~np.isnan(data).any(axis=1)]
    #print(f"After nan removal: {data.shape}")

    # Fill up to num_points (keep strongest points)
    for i, row in enumerate(data[:num_points]):
        # if i == 0:  
        #     print("\n--- RADAR DEBUG INFO ---")
        #     print(f"Type of pc: {type(pointcloud)}") # Changed pc to pointcloud
        #     print(f"Raw row values: {row}")
    
        #     if hasattr(pointcloud, 'dtype') and pointcloud.dtype.names:
        #         print(f"Column names: {pointcloud.dtype.names}") # Changed pc to pointcloud
        #     print("------------------------\n")
        radar_np[:, i] = row.astype(np.float32)
    
    # Normalisation (RADAR_MEAN / RADAR_STD) happens inside RadarEncoderV3, on the feature copy
    # of real points only: padding must stay exactly 0 to be recognised, and sampling /
    # grouping need xyz in metres.

    #print(f"After fill: {radar_np.shape}")
    return radar_np

def random_dropout(radar_np: np.ndarray, drop_prob: float):
    """
    Randomly zeroes ~drop_prob fraction of valid points (first 3 channels).
    """ 
    #print(f"Applying random dropout drop_prob: {drop_prob}")
    out = radar_np.copy()
    valid = ~(out[:3] == 0).all(axis=0)
    idxs = np.where(valid)[0]
    n_drop = int(len(idxs) * drop_prob)
    if n_drop > 0:
        drop = np.random.choice(idxs, n_drop, replace=False)
        out[:, drop] = 0.0
    return out

def _augment_points_like_image(arr, T, flip=False, angle_deg=0.0):
    """Flip / rotation of the image applied to the real points of a (C, N) cloud in the camera frame
    (see calibration.augment_in_camera_frame); zero padding stays zero."""
    valid = ~(arr[:3] == 0).all(axis=0)
    if not valid.any() or (not flip and not angle_deg):
        return arr
    out = arr.copy()
    out[:3, valid] = calibration.augment_in_camera_frame(arr[:3, valid].T.astype(np.float64), T,
                                                         flip=flip, angle_deg=angle_deg,
                                                         fy_over_fx=INPUT_FY_OVER_FX,
                                                         flip_shift=INPUT_FLIP_SHIFT).T
    return out

# Pixel aspect of the (squashed) model input, for rotating points like the image
_K_INPUT = calibration.intrinsics_for(INPUT_IMAGE_WIDTH, INPUT_IMAGE_HEIGHT)
INPUT_FY_OVER_FX = _K_INPUT[1, 1] / _K_INPUT[0, 0]
INPUT_FLIP_SHIFT = (INPUT_IMAGE_WIDTH - 1 - 2 * _K_INPUT[0, 2]) / _K_INPUT[0, 0]

def _usable_sensor_subsets():
    """SENSOR_SUBSET_PROBS restricted to the sensors this model uses, renormalised (None = off)."""
    if SENSOR_SUBSET_PROBS is None:
        return None
    used = {"camera"} | ({"radar"} if USE_RADAR else set()) | ({"lidar"} if USE_LIDAR else set())
    subsets = [(frozenset(s), p) for s, p in SENSOR_SUBSET_PROBS.items() if p > 0 and set(s) <= used]
    if not subsets:
        raise ValueError(f"SENSOR_SUBSET_PROBS has no subset of the sensors in use ({sorted(used)})")
    total = sum(p for _, p in subsets)
    return [s for s, _ in subsets], [p / total for _, p in subsets]

SENSOR_SUBSETS = _usable_sensor_subsets()

def sample_sensor_subset():
    """The sensors kept on for one training sample (all sensors in use if subsets are off)."""
    if NO_INPUT_P > 0 and random.random() < NO_INPUT_P:
        return frozenset()  # every sensor off, empty target (NO_INPUT_P)
    if SENSOR_SUBSETS is None:
        return frozenset({"camera", "radar", "lidar"})
    subsets, probs = SENSOR_SUBSETS
    # Python's random: PyTorch reseeds it in every DataLoader worker, unlike NumPy's global RNG
    return random.choices(subsets, weights=probs)[0]

def _apply_darkness(img_pil, reliability):
    """
    Low light: the image is scaled by a gain between DARKNESS_MIN_GAIN and 0.5 (log-uniform), gets
    sensor noise of a few grey levels and 8-bit rounding, so shadow detail is lost as in a real dark
    frame. Half of the time the camera's auto-gain brightens it back, which amplifies the noise.
    reliability (H, W) is scaled in place: 1 at gain 0.5 down to DARKNESS_MIN_RELIABILITY at
    DARKNESS_MIN_GAIN (log scale).
    """
    gain = math.exp(random.uniform(math.log(DARKNESS_MIN_GAIN), math.log(0.5)))
    img = np.array(img_pil).astype(np.float32) * gain
    img = np.round(np.clip(img + np.random.normal(0.0, random.uniform(1.0, 4.0), img.shape), 0, 255))
    if random.random() < 0.5:
        img = np.clip(img / gain, 0, 255)
    frac = math.log(gain / DARKNESS_MIN_GAIN) / math.log(0.5 / DARKNESS_MIN_GAIN)
    reliability *= DARKNESS_MIN_RELIABILITY + (1.0 - DARKNESS_MIN_RELIABILITY) * frac
    return Image.fromarray(img.astype(np.uint8))


def _apply_glare(img_pil, reliability):
    """
    Over-exposure: a bright blob (sun, lamp or reflection) with random centre, size and strength,
    and in half of the cases a global exposure gain of 1.3-2.5. reliability (H, W) is scaled in place
    by how much the blob washes a pixel out, and set to 0 where the glare saturates a pixel (all channels
    >= 250) that was not saturated before (an already white sky keeps its value).
    """
    img = np.array(img_pil).astype(np.float32)
    was_saturated = (img >= 250).all(axis=2)
    h, w = reliability.shape
    if random.random() < 0.5:
        img *= random.uniform(1.3, 2.5)
    cy, cx = random.uniform(0, h), random.uniform(0, w)
    radius = random.uniform(0.15, 0.5) * max(h, w)
    yy, xx = np.mgrid[0:h, 0:w]
    alpha = random.uniform(0.5, 1.5) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * radius ** 2))
    img = np.clip(img + alpha[..., None] * 255.0, 0, 255)
    reliability *= np.clip(1.0 - alpha, 0.0, 1.0).astype(np.float32)
    reliability[(img >= 250).all(axis=2) & ~was_saturated] = 0.0
    return Image.fromarray(img.astype(np.uint8))


def create_lidar_np_array(pointcloud: np.ndarray, num_points: int, fov_horizontal=LIDAR_FOV_HORIZONTAL, fov_vertical=LIDAR_FOV_VERTICAL):
    """
    Samples up to num_points from raw pointcloud, handles different DATA formats.
    Returns np array of shape [C, num_points].
    
    fov_horizontal: Tuple (min_deg, max_deg) oder None. Filtert Punkte nach Azimut-Winkel.
    fov_vertical: Tuple (min_deg, max_deg) oder None. Filtert Punkte nach Elevations-Winkel.
    """
    # Initialize and Select fields
    if DATA == "TOWTRUCK":
        C = 4 
        data = pointcloud[:, [0,1,2,3]]  # x(0), y(1), z(2), intensity(3) Ignored normal_x(4), normal_y(5), normal_z(6), curvature(7)
    elif DATA == "OHW":
        C = 4 # TBD
        data = pointcloud
    elif DATA == "ZOD":
        C = 4 # TBD
        data = pointcloud
    elif DATA == "HUSKY":
        C = 4
        data = pointcloud[:, [0,1,2,3]]

    lidar_np = np.zeros((C, num_points), dtype=np.float32)
    #lidar_np = simulate_radar_false_detections(num_points)

    #print(f"Shape before nan removal: {data.shape}")
    # Remove NaNs
    data = data[~np.isnan(data).any(axis=1)]
    #print(f"After nan removal: {data.shape}")
    
    # Filter by FOV (Field of View)
    if fov_horizontal is not None or fov_vertical is not None:
        # Annahme: data[:, 0]=x, data[:, 1]=y, data[:, 2]=z
        x = data[:, 0]
        y = data[:, 1]
        z = data[:, 2]
        mask = np.ones(data.shape[0], dtype=bool)

        if fov_horizontal is not None:
            min_h, max_h = fov_horizontal
            # Azimut berechnen (Winkel in der XY-Ebene)
            azimuth = np.degrees(np.arctan2(y, x))
            mask &= (azimuth >= min_h) & (azimuth <= max_h)

        if fov_vertical is not None:
            min_v, max_v = fov_vertical
            # Elevation berechnen (Winkel zur XY-Ebene)
            dist_xy = np.sqrt(x**2 + y**2)
            elevation = np.degrees(np.arctan2(z, dist_xy))
            mask &= (elevation >= min_v) & (elevation <= max_v)
        
        data = data[mask]
        #print(f"After FOV filter: {data.shape}")

    # Fill up to num_points in this case random for now
    for i, row in enumerate(data[:num_points]):
        lidar_np[:, i] = row.astype(np.float32)
    #print(f"After fill: {lidar_np.shape}")
    return lidar_np

class SegmentationDataset(Dataset):
    """
    Unified dataset for segmentation with optional Lidar and Radar modalities.
    Supports random patch augmentation on training split only.
    When FUSION_AUGMENT is enabled, applies enhanced augmentations including
    ColorJitter, RandomHorizontalFlip (synced with mask & point clouds),
    RandomRotation (synced with mask), GaussianBlur, and radar noise/jitter.
    """
    def __init__(
        self,
        paths: list,
        transform: T.Compose = None,
        augment: bool = False,
        apply_radar_dropout: bool = False,
        track_disturbances: bool = False,
        cache_data: bool = False,
        return_reliability: bool = False,
    ):
        # paths: [images, (lidar), (radar), masks]
        self.image_paths = paths[0]
        idx = 1
        self.lidar_paths  = paths[idx] if USE_LIDAR   else None
        idx += USE_LIDAR
        self.radar_paths = paths[idx] if USE_RADAR else None
        idx += USE_RADAR
        self.mask_paths  = paths[idx]

        self.transform   = transform  # optional PIL transforms
        self.augment     = augment
        self.apply_radar_dropout = apply_radar_dropout
        self.num_radar_pts     = RADAR_PTS
        self.num_lidar_pts     = LIDAR_PTS
        self.cache_data = cache_data
        # Adds a (1, H, W) camera-reliability map before the mask: [img, (lidar), (radar), reliability, mask]
        self.return_reliability = return_reliability
        self.cache = []
        self.use_fusion_augment = FUSION_AUGMENT and augment

        # Base transforms: resize, to_tensor, normalize
        self.resize    = T.Resize((INPUT_IMAGE_HEIGHT, INPUT_IMAGE_WIDTH))
        # Nearest neighbour keeps masks strictly 0/1 (bilinear made soft edges that
        # the IoU's .to(torch.int) then truncated to background)
        self.resize_mask = T.Resize((INPUT_IMAGE_HEIGHT, INPUT_IMAGE_WIDTH),
                                    interpolation=T.InterpolationMode.NEAREST)
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=[0.485,0.456,0.406],
                                     std=[0.229,0.224,0.225])
        # # Random erasing (kept from original)
        # if self.augment:
        #     self.random_erasing = T.RandomErasing(
        #     p=0.7,
        #     scale=(0.15,0.4),
        #     ratio=(0.3,3.3),
        #     value=0.
        #     )

        # Enhanced augmentations (FUSION_AUGMENT)
        if self.use_fusion_augment:
            self.color_jitter = T.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1
            )
            self.gaussian_blur = T.GaussianBlur(kernel_size=(3, 7), sigma=(0.1, 2.0))
            print("[INFO] FUSION_AUGMENT enabled: ColorJitter, HFlip, Rotation, GaussianBlur, Radar noise/jitter")
        
        if self.cache_data:
            print(f"[INFO] Caching {len(self.image_paths)} samples into RAM...")
            from tqdm import tqdm
            for i in tqdm(range(len(self.image_paths))):
                self.cache.append(self.load_sample(i))
            print(f"[INFO] Caching complete.")

    def load_sample(self, idx):
        """Load raw data: PIL images and numpy point clouds (no augmentation here)."""
        # Load image and mask as PIL
        img = Image.open(self.image_paths[idx]).convert("RGB")
        msk = Image.open(self.mask_paths[idx]).convert("L")
        
        # Resize to model input
        img = self.resize(img)
        msk = self.resize_mask(msk)

        # Optional LIDAR-Sensor
        lidar_np = None
        if USE_LIDAR:
            pc = np.load(self.lidar_paths[idx])
            if USE_PROJECTION_PRIOR:
                # One fixed LiDAR->camera transform for every recording period (projection prior)
                frame = os.path.splitext(os.path.basename(self.lidar_paths[idx]))[0]
                pc = calibration.rectify_lidar(pc, frame.split('_')[0])
            lidar_np = create_lidar_np_array(pc, num_points=self.num_lidar_pts)

        # Radar: load
        radar_np = None
        if USE_RADAR:
            pc = np.load(self.radar_paths[idx])
            radar_np = create_radar_np_array(pc, num_points=self.num_radar_pts)

        if self.use_fusion_augment:
            # Store as PIL for spatial augmentations in __getitem__
            return (img, lidar_np, radar_np, msk)
        else:
            # Convert to tensors immediately (original behavior)
            img = self.to_tensor(img)
            img = self.normalize(img)
            msk = self.to_tensor(msk)
            return (img, lidar_np, radar_np, msk)


    #Helper function for brightness augmentation

    def _apply_black_patch(self, img_pil, num_patches=(1, 3), area_frac=(0.02, 0.15), reliability=None):
        """
        Draws 1-3 random rectangular black patches onto the image (fully black, value 0).
        Operates on PIL image directly, before ToTensor/Normalize.
        If given, the (H, W) reliability map is set to 0 inside the patches.
        """
        import random as _random

        img_np = np.array(img_pil)
        h, w = img_np.shape[:2]
        n_patches = _random.randint(*num_patches)

        for _ in range(n_patches):
            # Pick a target patch area as a fraction of total image area
            target_area = _random.uniform(*area_frac) * h * w
            aspect_ratio = _random.uniform(0.3, 3.3)

            patch_h = int(round((target_area * aspect_ratio) ** 0.5))
            patch_w = int(round((target_area / aspect_ratio) ** 0.5))

            patch_h = min(patch_h, h)
            patch_w = min(patch_w, w)

            if patch_h <= 0 or patch_w <= 0:
                continue

            y0 = _random.randint(0, h - patch_h)
            x0 = _random.randint(0, w - patch_w)

            img_np[y0:y0 + patch_h, x0:x0 + patch_w] = 0  # fully black
            if reliability is not None:
                reliability[y0:y0 + patch_h, x0:x0 + patch_w] = 0.0

        return Image.fromarray(img_np)

    def _apply_fusion_augmentations(self, img_pil, msk_pil, radar_np, lidar_np):
        """
        Apply enhanced augmentations (FUSION_AUGMENT).
        Spatial transforms (flip, rotation) are synchronized across image, mask, and point clouds.
        Returns: (img_tensor, msk_tensor, radar_np, lidar_np, reliability_tensor)
        reliability_tensor (1, H, W): how usable the camera is per pixel after the camera
        degradations, 1 = clean, 0 = blacked out or heavily corrupted (camera-trust gate target).
        """
        import random

        # --- 1. Synchronized Horizontal Flip (p=0.5) ---
        if random.random() < 0.5:
            img_pil = TF.hflip(img_pil)
            msk_pil = TF.hflip(msk_pil)
            if USE_PROJECTION_PRIOR:
                # Mirror in the camera frame, so each point still projects onto its image content
                # (the radar sits 20 cm to the side: mirroring in its own frame would shift it)
                if radar_np is not None:
                    radar_np = _augment_points_like_image(radar_np, calibration.radar_to_cam(), flip=True)
                if lidar_np is not None:
                    lidar_np = _augment_points_like_image(lidar_np, calibration.lidar_nominal_to_cam(), flip=True)
            else:
                # Flip point clouds: negate y-coordinate (index 1)
                if radar_np is not None:
                    radar_np = radar_np.copy()
                    radar_np[1, :] = -radar_np[1, :]  # y = -y
                if lidar_np is not None:
                    lidar_np = lidar_np.copy()
                    lidar_np[1, :] = -lidar_np[1, :]  # y = -y

        # --- 2. Synchronized Random Rotation (±10°) ---
        if random.random() < 0.5:
            angle = random.uniform(-10, 10)
            img_pil = TF.rotate(img_pil, angle, fill=0)
            msk_pil = TF.rotate(msk_pil, angle, fill=0)
            if USE_PROJECTION_PRIOR:
                # Rotate the points about the camera's optical axis by the same angle
                if radar_np is not None:
                    radar_np = _augment_points_like_image(radar_np, calibration.radar_to_cam(), angle_deg=angle)
                if lidar_np is not None:
                    lidar_np = _augment_points_like_image(lidar_np, calibration.lidar_nominal_to_cam(), angle_deg=angle)
            # Without the projection prior the points are not rotated: small angles have minimal
            # effect on 3D sensor coordinates and the model does not use pixel positions

        # --- 3. ColorJitter (image only) ---
        if random.random() < 0.7:
            img_pil = self.color_jitter(img_pil)

        # Camera reliability per pixel, reduced by the degradations below (gate supervision target)
        reliability = np.ones((img_pil.height, img_pil.width), dtype=np.float32)

        # --- 4. GaussianBlur (image only, p=0.3) ---
        if random.random() < 0.3:
            img_pil = self.gaussian_blur(img_pil)

        # --- 4b. Strong blur (camera degradation) ---
        if STRONG_BLUR_AUGMENT and random.random() < STRONG_BLUR_P:
            sigma = random.uniform(1.0, STRONG_BLUR_MAX_SIGMA)
            img_pil = img_pil.filter(ImageFilter.GaussianBlur(radius=sigma))
            reliability *= max(0.0, 1.0 - sigma / STRONG_BLUR_MAX_SIGMA)

        # -- Sensors switched off for this sample (SENSOR_SUBSET_PROBS), else the old camera dropout
        sensors_on = sample_sensor_subset()
        if SENSOR_SUBSETS is not None:
            camera_off = "camera" not in sensors_on
            patch = not camera_off and random.random() < 0.2
        else:
            r = random.random()
            camera_off = r < CAMERA_DROPOUT_P or not sensors_on
            patch = CAMERA_DROPOUT_P <= r < CAMERA_DROPOUT_P + 0.2
        if camera_off:
            # Full blackout: camera off
            img_pil = Image.fromarray(np.zeros_like(np.array(img_pil)))
            reliability[:] = 0.0
        elif patch:
            # 1-3 black patches
            img_pil = self._apply_black_patch(img_pil, reliability=reliability)
        # An empty cloud (all padding) is what a disconnected sensor gives the model
        if radar_np is not None and "radar" not in sensors_on:
            radar_np = np.zeros_like(radar_np)
        if lidar_np is not None and "lidar" not in sensors_on:
            lidar_np = np.zeros_like(lidar_np)

        # --- 4d. Darkness or glare (camera degradation) ---
        if LIGHTING_AUGMENT and not camera_off:
            r = random.random()
            if r < DARKNESS_P:
                img_pil = _apply_darkness(img_pil, reliability)
            elif r < DARKNESS_P + GLARE_P:
                img_pil = _apply_glare(img_pil, reliability)

        # --- 4c. Gaussian pixel noise (camera degradation) ---
        if NOISE_AUGMENT and not camera_off and random.random() < NOISE_AUGMENT_P:
            std = random.uniform(5.0, NOISE_AUGMENT_MAX_STD)
            noisy = np.array(img_pil).astype(np.float32) + np.random.normal(0.0, std, (img_pil.height, img_pil.width, 3))
            img_pil = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
            reliability *= max(0.0, 1.0 - std / NOISE_AUGMENT_MAX_STD)

        # --- 5. Convert to tensors ---
        img = self.to_tensor(img_pil)
        img = self.normalize(img)
        msk = self.to_tensor(msk_pil)
        if not sensors_on:
            msk = torch.zeros_like(msk)  # no input: no floor to predict
        reliability = torch.from_numpy(reliability)[None]

        # --- 6. Radar-specific augmentations ---
        if radar_np is not None:
            radar_np = radar_np.copy()
            # Point jitter: add Gaussian noise to x,y,z (channels 0,1,2), p=0.5
            if random.random() < 0.5:
                # Only jitter valid (non-zero) points
                valid_mask = ~(radar_np[:3] == 0).all(axis=0)
                noise_xyz = np.random.normal(0, RADAR_JITTER_STD, size=(3, radar_np.shape[1])).astype(np.float32)
                radar_np[:3, valid_mask] += noise_xyz[:, valid_mask]

            # RCS/velocity noise: add noise proportional to value, p=0.3
            if random.random() < 0.3 and radar_np.shape[0] >= 5:
                valid_mask = ~(radar_np[:3] == 0).all(axis=0)
                for ch in ([3, 4] if valid_mask.any() else []):  # nothing to perturb in an empty cloud  # rcs/v_rad channels
                    ch_std = np.abs(radar_np[ch, valid_mask]).mean() * 0.1 + 1e-6
                    noise = np.random.normal(0, ch_std, size=valid_mask.sum()).astype(np.float32)
                    radar_np[ch, valid_mask] += noise

        # --- 7. Lidar-specific augmentations (point jitter) ---
        if lidar_np is not None:
            lidar_np = lidar_np.copy()
            if random.random() < 0.5:
                valid_mask = ~(lidar_np[:3] == 0).all(axis=0)
                noise_xyz = np.random.normal(0, LIDAR_JITTER_STD, size=(3, lidar_np.shape[1])).astype(np.float32)
                lidar_np[:3, valid_mask] += noise_xyz[:, valid_mask]

        return img, msk, radar_np, lidar_np, reliability

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        if self.cache_data:
            img, lidar_np, radar_np, msk = self.cache[idx]
            if self.use_fusion_augment:
                # img/msk are still PIL when fusion_augment, copy point clouds
                radar_np_copy = radar_np.copy() if radar_np is not None else None
                lidar_np_copy = lidar_np.copy() if lidar_np is not None else None
                img, msk, radar_np_copy, lidar_np_copy, reliability = self._apply_fusion_augmentations(
                    img.copy(), msk.copy(), radar_np_copy, lidar_np_copy
                )
                # Apply random erasing on tensor
                #img = self.random_erasing(img)

                # Apply dropout
                lidar = None
                if USE_LIDAR:
                    curr_lidar_np = lidar_np_copy
                    if self.apply_radar_dropout and LIDAR_DROPOUT > 0.0:
                        curr_lidar_np = random_dropout(curr_lidar_np, drop_prob=LIDAR_DROPOUT)
                    lidar = torch.from_numpy(curr_lidar_np).float()

                radar = None
                if USE_RADAR:
                    curr_radar_np = radar_np_copy
                    if self.apply_radar_dropout and RADAR_DROPOUT > 0.0:
                        curr_radar_np = random_dropout(curr_radar_np, drop_prob=RADAR_DROPOUT)
                    radar = torch.from_numpy(curr_radar_np).float()

                items = [img]
                if USE_LIDAR: items.append(lidar)
                if USE_RADAR: items.append(radar)
                if self.return_reliability:
                    items.append(reliability)
                items.append(msk)
                return items
            else:
                # Original cached behavior (img/msk are tensors)
                if self.augment:
                    img = img.clone()
        else:
            img, lidar_np, radar_np, msk = self.load_sample(idx)
            if self.use_fusion_augment:
                # Apply fusion augmentations (img/msk are PIL)
                radar_np_copy = radar_np.copy() if radar_np is not None else None
                lidar_np_copy = lidar_np.copy() if lidar_np is not None else None
                img, msk, radar_np_copy, lidar_np_copy, reliability = self._apply_fusion_augmentations(
                    img, msk, radar_np_copy, lidar_np_copy
                )
                #img = self.random_erasing(img)

                lidar = None
                if USE_LIDAR:
                    curr_lidar_np = lidar_np_copy
                    if self.apply_radar_dropout and LIDAR_DROPOUT > 0.0:
                        curr_lidar_np = random_dropout(curr_lidar_np, drop_prob=LIDAR_DROPOUT)
                    lidar = torch.from_numpy(curr_lidar_np).float()

                radar = None
                if USE_RADAR:
                    curr_radar_np = radar_np_copy
                    if self.apply_radar_dropout and RADAR_DROPOUT > 0.0:
                        curr_radar_np = random_dropout(curr_radar_np, drop_prob=RADAR_DROPOUT)
                    radar = torch.from_numpy(curr_radar_np).float()

                items = [img]
                if USE_LIDAR: items.append(lidar)
                if USE_RADAR: items.append(radar)
                if self.return_reliability:
                    items.append(reliability)
                items.append(msk)
                return items

        # --- Original (non-fusion-augment) path ---
        # Random erasing augmentation (image only)
        #if self.augment:
            #img = self.random_erasing(img)

        # Apply additional user-specified transforms
        if self.transform:
            msk = self.transform(msk)

        # Optional LIDAR-Sensor
        lidar = None
        if USE_LIDAR:
            curr_lidar_np = lidar_np.copy() if self.cache_data else lidar_np
            if self.apply_radar_dropout and LIDAR_DROPOUT > 0.0:
                curr_lidar_np = random_dropout(curr_lidar_np, drop_prob=LIDAR_DROPOUT)
            lidar = torch.from_numpy(curr_lidar_np).float()

        # Radar: load and normalize
        radar = None
        if USE_RADAR:
            curr_radar_np = radar_np.copy() if self.cache_data else radar_np
            if self.apply_radar_dropout and RADAR_DROPOUT > 0.0:
                curr_radar_np = random_dropout(curr_radar_np, drop_prob=RADAR_DROPOUT)
            radar = torch.from_numpy(curr_radar_np).float()

        # Prepare output tuple
        items = [img]
        if USE_LIDAR:
            items.append(lidar)
        if USE_RADAR:
            items.append(radar)
        if self.return_reliability:
            items.append(torch.ones_like(img[:1]))
        items.append(msk)

        return items

