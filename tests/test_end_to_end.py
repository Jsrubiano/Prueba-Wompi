import numpy as np
import pandas as pd
import pytest

from price_range.artifact import PriceRangeModel
from price_range.data import DataValidationError
from price_range.predict import predict_file
from price_range.train import file_fingerprint, train


@pytest.fixture
def trained(config, listings, tmp_path):
    config.model["max_iter"] = 30
    data_path = tmp_path / "train.csv"
    listings.to_csv(data_path, index=False)
    model, metadata = train(config, data_path)
    model_path = tmp_path / "model.joblib"
    model.save(model_path)
    return model_path, metadata


def _predict(listings, model_path, tmp_path, **kwargs):
    listings.to_csv(tmp_path / "in.csv", index=False)
    predict_file(tmp_path / "in.csv", tmp_path / "out" / "out.csv", model_path, **kwargs)
    return pd.read_csv(tmp_path / "out" / "out.csv")


def test_train_and_predict(trained, config, listings, tmp_path):
    model_path, metadata = trained
    assert metadata["test_metrics"]["macro_f1"] > 0.6
    output = _predict(listings.drop(columns="priceRange"), model_path, tmp_path)
    assert output.columns.tolist() == ["uid", "priceRange"]
    assert output["uid"].tolist() == listings["uid"].tolist()
    assert set(output["priceRange"]) <= set(config.labels)
    # Los datos sintéticos son fáciles: si falla, las etiquetas o el modelo final están mal.
    assert (output["priceRange"] == listings["priceRange"]).mean() > 0.8


def test_confidence_is_probability_of_predicted_class(trained, listings, tmp_path):
    output = _predict(listings, trained[0], tmp_path, with_confidence=True)
    model = PriceRangeModel.load(trained[0])
    probabilities = model.pipeline.predict_proba(listings[model.input_columns])
    np.testing.assert_allclose(output["confidence"], probabilities.max(axis=1), atol=1e-4)


def test_final_model_uses_all_records(trained, listings):
    model = PriceRangeModel.load(trained[0])
    assert len(model.pipeline.named_steps["neighborhood"].target_) == len(listings)


def test_metrics_come_from_unseen_records(config, listings, tmp_path):
    """Con etiquetas al azar no hay nada que aprender: un buen puntaje delataría una fuga."""
    shuffled = listings["priceRange"].sample(frac=1, random_state=0).to_numpy()
    listings.assign(priceRange=shuffled).to_csv(tmp_path / "random.csv", index=False)
    config.model.update(max_iter=100, learning_rate=0.3, min_samples_leaf=2)
    _, metadata = train(config, tmp_path / "random.csv")
    assert metadata["test_metrics"]["macro_f1"] < 0.4


def test_records_without_id_are_rejected(trained, listings, tmp_path):
    with pytest.raises(DataValidationError, match="uid"):
        _predict(listings.astype({"uid": object}).replace({"uid": {0: None}}), trained[0], tmp_path)


@pytest.mark.parametrize(
    "content", [b"", "uid,a\n1,ni\u00f1o\n".encode("latin-1"), b"uid;latitude\n1;30.2\n"]
)
def test_unreadable_files_give_a_clear_message(content, trained, tmp_path):
    (tmp_path / "bad.csv").write_bytes(content)
    with pytest.raises(DataValidationError, match="UTF-8|punto y coma"):
        predict_file(tmp_path / "bad.csv", tmp_path / "out.csv", trained[0])


def test_metadata_traces_data_and_config(trained, config, listings, tmp_path):
    _, metadata = trained
    assert metadata["config"]["model"] == config.model
    changed_path = tmp_path / "changed.csv"
    listings.assign(yearBuilt=1999).to_csv(changed_path, index=False)
    assert metadata["data_sha256"] == file_fingerprint(tmp_path / "train.csv")
    assert metadata["data_sha256"] != file_fingerprint(changed_path)


def test_predict_tolerates_dirty_values(trained, listings, tmp_path):
    batch = listings.drop(columns="priceRange").head(5).astype(object)
    batch.loc[0, ["description", "latitude", "homeType", "hasSpa"]] = np.nan
    batch.loc[1, "homeType"] = "Castillo"
    batch.loc[2, "yearBuilt"] = "desconocido"
    output = _predict(batch, trained[0], tmp_path, with_confidence=True)
    assert output["priceRange"].notna().all()
    assert output["confidence"].between(0.2, 1).all()


def test_predict_accepts_empty_batch(trained, listings, tmp_path):
    output = _predict(listings.drop(columns="priceRange").head(0), trained[0], tmp_path)
    assert output.empty and output.columns.tolist() == ["uid", "priceRange"]


def test_predict_reports_missing_columns(trained, listings, tmp_path):
    with pytest.raises(DataValidationError, match="latitude"):
        _predict(listings.drop(columns="latitude"), trained[0], tmp_path)


def test_train_rejects_unknown_labels(config, listings, tmp_path):
    listings.loc[0, "priceRange"] = "gratis"
    listings.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(DataValidationError, match="gratis"):
        train(config, tmp_path / "bad.csv")
