"""isaac_to_livox conversion, checked against Isaac's message layout and FAST-LIO's Livox handler rules."""
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField

from husky_isaac_bridge.isaac_to_livox import (ELEV_MAX_DEG, ELEV_MIN_DEG, LIVOX_LINES, N_LINES, TAG_NORMAL,
                                               cloud_fields, convert, lines_from_elevation)


def isaac_cloud(xyz, intensity, t_ns):
    """PointCloud2 laid out as Isaac 6.2's RTX lidar helper publishes it (seen on /livox/points_raw):
    x y z intensity float32 at 0/4/8/12, timestamp uint32 count 2 at 16, point_step 24."""
    n = len(xyz)
    rec = np.zeros(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'), ('ts', '<u8')])
    rec['x'], rec['y'], rec['z'] = xyz.T
    rec['intensity'] = intensity
    rec['ts'] = t_ns
    msg = PointCloud2()
    msg.fields = [PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                  PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                  PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
                  PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
                  PointField(name='timestamp', offset=16, datatype=PointField.UINT32, count=2)]
    msg.height, msg.width, msg.point_step, msg.row_step = 1, n, 24, 24 * n
    msg.is_dense = True
    msg.data = rec.tobytes()
    return msg


def test_timestamp_words_recombine_to_ns():
    t = np.array([10_200_000_000, 10_299_999_999], np.uint64)  # 10.2 s and just under 10.3 s, above 2**32
    xyz, inten, t_ns = cloud_fields(isaac_cloud(np.ones((2, 3), np.float32), np.zeros(2), t))
    assert t_ns.tolist() == t.tolist()


def test_offsets_are_relative_to_the_first_point_and_sorted():
    t = np.array([10_250_000_000, 10_200_000_000, 10_299_000_000], np.uint64)
    xyz = np.array([[5, 0, -1], [6, 0, -1], [7, 0, -1]], np.float32)
    timebase, off, xyz_s, _, _ = convert(xyz, np.zeros(3, np.float32), t)
    assert timebase == 10_200_000_000
    assert off.dtype == np.uint32 and off.tolist() == [0, 50_000_000, 99_000_000]
    assert xyz_s[:, 0].tolist() == [6, 5, 7], "points must move with their times"


def test_every_profile_emitter_maps_to_its_livox_line():
    elev = np.radians(np.linspace(ELEV_MIN_DEG, ELEV_MAX_DEG, N_LINES))
    r = 10.0
    xyz = np.c_[r * np.cos(elev), np.zeros(N_LINES), r * np.sin(elev)].astype(np.float32)
    assert lines_from_elevation(xyz).tolist() == [i % LIVOX_LINES for i in range(N_LINES)]


def test_output_passes_fast_lio_livox_filter():
    """FAST-LIO's avia_handler keeps a point only if line < scan_line (4) and (tag & 0x30) is 0x10 or 0x00."""
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-20, 20, (500, 3)).astype(np.float32)
    _, _, _, _, line = convert(xyz, rng.uniform(0, 1, 500).astype(np.float32),
                               np.arange(500, dtype=np.uint64) * 200_000)
    assert (line < 4).all()
    assert (TAG_NORMAL & 0x30) in (0x10, 0x00)


def test_reflectivity_is_clipped_to_uint8():
    _, _, _, refl, _ = convert(np.ones((3, 3), np.float32), np.array([-0.1, 0.5, 2.0], np.float32),
                               np.arange(3, dtype=np.uint64))
    assert refl.dtype == np.uint8 and refl.tolist() == [0, 128, 255]


def test_empty_scan():
    timebase, off, xyz, refl, line = convert(np.zeros((0, 3), np.float32), np.zeros(0, np.float32),
                                             np.zeros(0, np.uint64))
    assert len(off) == len(xyz) == len(refl) == len(line) == 0
