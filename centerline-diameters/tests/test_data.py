import numpy as np
import pytest
from centerline_diameters.data import make_records, prepare_sample, validate_groups


def test_groups_and_non_square_pixel_mapping():
    records = make_records("coronary", 7)
    validate_groups(records)
    assert len({r["object_id"] for r in records if r["image_id"] == records[0]["image_id"]}) == 2
    sample = prepare_sample(records[0], (40, 64))
    assert sample.image.shape == (3, 40, 64)
    assert sample.other.shape == sample.mask.shape == (40, 64)
    assert np.allclose(sample.transform.inverse(sample.tips), records[0]["tips"])
    with pytest.raises(ValueError, match="split"):
        validate_groups([records[0], dict(records[1], split="test")])
