import numpy as np
import polars as pl

from baseline import ID
from identity_experiment import ATTRIBUTES, FLAG, attach_identity, encode_identity, load_identity


def test_official_aliases_normalize_and_presence_preserves_the_spine(tmp_path):
    path = tmp_path / "test_identity.csv"
    columns = [name.replace("id_", "id-", 1) for name in ATTRIBUTES]
    data = {ID: [2, 3], **{name: [None, None] for name in columns}}
    data["DeviceType"] = ["desktop", None]
    pl.DataFrame(data).write_csv(path)

    raw = load_identity(path)
    joined = attach_identity(pl.DataFrame({ID: [3, 1, 2]}), raw)

    assert raw.columns == [ID, *ATTRIBUTES]
    assert joined[FLAG].to_list() == [1.0, 0.0, 1.0]
    assert joined["DeviceType"].to_list() == [None, None, "desktop"]


def test_identity_encoder_uses_only_training_vocabulary_and_keeps_missingness():
    frame = pl.DataFrame({
        FLAG: [1., 0., 1., 1.],
        "DeviceType": ["mobile", None, "mobile", "val_only"],
        "DeviceInfo": [None, None, None, "val_only"],
    }, schema_overrides={"DeviceInfo": pl.String})

    train, val, cats, unseen = encode_identity(frame, np.array([False, False, True, True]))

    assert cats == [1, 2]
    assert train[:, 0].tolist() == [1, 0]
    assert val[0, 1] == 0
    assert np.isnan(val[1, 1])
    assert np.isnan(val[:, 2]).all()
    assert unseen == {"DeviceType": 1, "DeviceInfo": 1}
