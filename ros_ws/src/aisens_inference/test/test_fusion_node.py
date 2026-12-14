"""Message conversions of fusion_node, without torch or the model."""
import numpy as np
import pytest
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header

from aisens_inference.fusion_node import cloud_to_array, image_to_bgr, make_image

F32, U8, U16 = PointField.FLOAT32, PointField.UINT8, PointField.UINT16


def cloud(fields, step, rows):
    """PointCloud2 from (name, offset, datatype) fields and one packed bytes object per point."""
    msg = PointCloud2()
    msg.fields = [PointField(name=n, offset=o, datatype=d, count=1) for n, o, d in fields]
    msg.height, msg.width, msg.point_step = 1, len(rows), step
    msg.row_step = step * len(rows)
    msg.is_dense = False
    msg.data = b''.join(rows)
    return msg


def test_mixed_field_types_keep_column_order():
    # The radar's trailing status fields may not be float32; columns must still line up
    rows = [np.array([1.5, -2.5], 'f4').tobytes() + np.array([7], 'u1').tobytes() + b'\0'
            + np.array([300], 'u2').tobytes()]
    arr = cloud_to_array(cloud([('x', 0, F32), ('y', 4, F32), ('status', 8, U8), ('peer', 10, U16)],
                               12, rows))
    assert arr.dtype == np.float32
    assert arr.tolist() == [[1.5, -2.5, 7.0, 300.0]]


def test_padding_between_fields_is_not_a_column():
    # FAST-LIO's PointXYZINormal leaves gaps between its fields
    row = np.array([1, 2, 3, 0, 9], 'f4').tobytes() + bytes(12)
    arr = cloud_to_array(cloud([('x', 0, F32), ('y', 4, F32), ('z', 8, F32), ('intensity', 16, F32)],
                               32, [row]))
    assert arr.tolist() == [[1.0, 2.0, 3.0, 9.0]]


def test_nan_survives_for_the_dataloader_to_filter():
    arr = cloud_to_array(cloud([('x', 0, F32)], 4, [np.array([np.nan], 'f4').tobytes()]))
    assert np.isnan(arr).all()


def test_empty_cloud_keeps_column_count():
    assert cloud_to_array(cloud([('x', 0, F32), ('y', 4, F32)], 8, [])).shape == (0, 2)


@pytest.mark.parametrize('encoding,pixel,expected', [
    ('bgr8', (10, 20, 30), (10, 20, 30)),
    ('rgb8', (10, 20, 30), (30, 20, 10)),
    ('mono8', (40,), (40, 40, 40)),
])
def test_image_to_bgr(encoding, pixel, expected):
    msg = Image(height=1, width=2, encoding=encoding, step=2 * len(pixel) + 3)  # row padding
    msg.data = bytes(pixel) * 2 + bytes(3)
    assert image_to_bgr(msg)[0, 1].tolist() == list(expected)


def test_image_to_bgr_rejects_unknown_encoding():
    with pytest.raises(ValueError):
        image_to_bgr(Image(height=1, width=1, encoding='32FC1', step=4, data=bytes(4)))


def test_mask_message_matches_the_projection_contract():
    header = Header(frame_id='oak_rgb_camera_optical_frame')
    header.stamp.sec = 1790000000
    msg = make_image(np.array([[0, 255, 0]], dtype=np.uint8), header, 'mono8')
    assert (msg.encoding, msg.height, msg.width, msg.step) == ('mono8', 1, 3, 3)
    assert msg.header == header
    assert set(bytes(msg.data)) == {0, 255}
