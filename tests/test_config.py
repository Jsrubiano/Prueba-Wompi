import copy

import pytest
import yaml

from price_range.config import Config, load_config
from price_range.pipeline import build_pipeline
from price_range.train import train

NUMERIC = load_config("config/config.yaml").features["numeric"]
REMOVABLE = [name for name in NUMERIC if name not in ("latitude", "longitude")]


@pytest.mark.parametrize("removed", [*REMOVABLE, "hasSpa"])
def test_features_can_be_removed_from_config(removed, config, listings, tmp_path):
    features = copy.deepcopy(config.features)
    for group in ("numeric", "boolean"):
        features[group] = [name for name in features[group] if name != removed]
    small = Config(config.paths, config.data, features, {"max_iter": 5}, config.training)
    listings.drop(columns=removed).to_csv(tmp_path / "train.csv", index=False)
    model, _ = train(small, tmp_path / "train.csv")
    assert removed not in model.input_columns


def _write(tmp_path, change):
    content = yaml.safe_load(open("config/config.yaml", encoding="utf-8"))
    change(content)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c["features"]["numeric"].remove("latitude"), "latitude"),
        (lambda c: c["data"].update(labels=["a", "a"]), "labels"),
        (lambda c: c["features"].update(living_area_range=[15000, 500]), "living_area_range"),
        (lambda c: c["training"].update(test_size=5), "test_size"),
        (lambda c: c["training"].pop("test_size"), "test_size"),
        (lambda c: c.pop("model"), "model"),
        (lambda c: c["features"].pop("neighborhood"), "features.neighborhood"),
        (lambda c: c["features"].pop("cleaning"), "features.cleaning"),
        (lambda c: c["data"].pop("id_column"), "data.id_column"),
        (lambda c: c["features"]["cleaning"].pop("max_lot_acres"), "features.cleaning"),
        (lambda c: c["features"]["neighborhood"].pop("n_neighbors"), "features.neighborhood"),
        (lambda c: c.update(model=None), "model está vacía"),
        (lambda c: c["features"]["numeric"].append("priceRange"), "variable objetivo"),
        (lambda c: c["features"]["numeric"].append("yearBuilt"), "repetidas"),
    ],
)
def test_invalid_config_is_rejected(change, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        load_config(_write(tmp_path, change))


@pytest.mark.parametrize("name", ["learning_rat", "random_state"])
def test_invalid_hyperparameter_is_rejected(name, config):
    config.model[name] = 1
    with pytest.raises(ValueError, match=name):
        build_pipeline(config)
