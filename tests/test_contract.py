"""Lo que promete el README: métricas, configuración, comandos y modelo publicado."""

import numpy as np
import pandas as pd
import pytest

from price_range.artifact import PriceRangeModel
from price_range.evaluation import ordinal_metrics
from price_range.features import NeighborhoodPriceLevel, haversine_km
from price_range.pipeline import build_pipeline
from price_range.predict import main as predict_main
from price_range.train import main as train_main


def test_ordinal_metrics_known_values():
    # Kappa a mano: 1 - 5 / 8 (suma de errores al cuadrado, observada y esperada por azar).
    metrics = ordinal_metrics(np.array([0, 1, 2, 3]), np.array([0, 2, 2, 1]))
    assert metrics["within_one_class"] == 0.75
    assert metrics["quadratic_kappa"] == pytest.approx(0.375)


def test_config_reaches_the_pipeline(config):
    config.model["max_iter"] = 7
    config.features["neighborhood"]["n_neighbors"] = 3
    steps = build_pipeline(config).named_steps
    assert steps["model"].get_params().items() >= config.model.items()
    assert steps["neighborhood"].n_neighbors == 3


def test_nearest_neighbors_weigh_more():
    X = pd.DataFrame({"latitude": [30.0, 30.0, 30.012], "longitude": [-97.0, -97.011, -97.0]})
    encoder = NeighborhoodPriceLevel(n_neighbors=2).fit(X, np.array([0, 4, 2]))
    level = encoder.transform(X.head(1))[encoder.output_column].iloc[0]
    # A 30° de latitud, 0,011° de longitud (1,06 km) está más cerca que 0,012° de latitud (1,33 km).
    near, far = 1 / 0.1, 1 / (haversine_km(30.0, -97.0, 30.0, -97.011) + 0.1)
    assert level == pytest.approx(4 * far / (near + far))


def test_derived_features(config, listings):
    center = config.features["city_center"]
    batch = listings.head(1).assign(
        latitude=center["latitude"],
        longitude=center["longitude"] + 0.1,
        numOfBathrooms=2.0,
        numOfBedrooms=3,
        garageSpaces=1,
        numOfPatioAndPorchFeatures=2,
    )
    result = build_pipeline(config).named_steps["listing"].fit_transform(batch).iloc[0]
    assert result["distance_to_center_km"] == pytest.approx(9.6, abs=0.01)
    assert result["total_rooms"] == 5
    for column in config.features["numeric"]:
        assert result[column] == batch[column].iloc[0]


def test_commands_from_raw_csv_to_predictions(listings, tmp_path):
    shuffled = listings.sample(frac=1, random_state=1)
    shuffled.to_csv(tmp_path / "train.csv", index=False)
    batch = pd.concat([shuffled, shuffled.head(1)]).drop(columns="priceRange")
    batch["uid"] = "00" + batch["uid"].astype(str)
    batch.to_csv(tmp_path / "in.csv", index=False)
    model, metrics, output = (str(tmp_path / n) for n in ("m.joblib", "m.json", "out.csv"))
    train_main(["--data", str(tmp_path / "train.csv"), "--model", model, "--metrics", metrics])
    paths = ["--input", str(tmp_path / "in.csv"), "--output", output, "--model", model]
    predict_main([*paths, "--with-confidence"])
    result = pd.read_csv(output, dtype={"uid": str})
    assert result.columns.tolist() == ["uid", "priceRange", "confidence"]
    assert result["uid"].tolist() == batch["uid"].tolist()


def test_published_model_matches_config(config):
    model = PriceRangeModel.load(config.paths["model"])
    assert model.labels == config.labels
    assert model.input_columns == config.input_columns
    for section in ("features", "model"):
        assert model.metadata["config"][section] == getattr(config, section), (
            f"{section} cambió en config.yaml: vuelve a entrenar el modelo"
        )
