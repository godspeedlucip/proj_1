import pytest
from suppnet.data import make_records, validate_groups


def test_vessel_and_case_partitions():
    records = make_records(42, 5)
    validate_groups(records)
    assert {r["split"] for r in records} == {"train", "test"}
    assert all(r["spacing_mm_xy"] is None for r in records)
    with pytest.raises(ValueError, match="case"):
        validate_groups(records + [dict(records[0], stage="ss")])
    with pytest.raises(ValueError, match="vessel"):
        validate_groups(records + [dict(records[0], split="test" if records[0]["split"] == "train" else "train")])
