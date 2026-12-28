"""Entrena el modelo desde el dato crudo: python -m price_range.train"""

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import sklearn
from sklearn.model_selection import train_test_split

from price_range import __version__
from price_range.artifact import PriceRangeModel
from price_range.config import DEFAULT_CONFIG_PATH, Config, load_config
from price_range.data import encode_target, read_listings
from price_range.evaluation import ordinal_metrics
from price_range.pipeline import build_pipeline

logger = logging.getLogger(__name__)


def file_fingerprint(path: str | Path) -> str:
    """Huella SHA-256 del archivo: cambia si cambia cualquier dato."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def train(config: Config, data_path: str | Path) -> tuple[PriceRangeModel, dict]:
    """Evalúa en un conjunto de prueba y reentrena con todos los datos para el artefacto final."""
    target_column = config.data["target_column"]
    listings = read_listings(
        data_path, [*config.input_columns, target_column], config.data["id_column"]
    )
    X = listings[config.input_columns]
    y = encode_target(listings[target_column], config.labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.training["test_size"],
        stratify=y,
        random_state=config.training["random_state"],
    )
    logger.info("Evaluando: %d de entrenamiento, %d de prueba", len(X_train), len(X_test))
    test_predictions = build_pipeline(config).fit(X_train, y_train).predict(X_test)
    metrics = ordinal_metrics(y_test, test_predictions)

    logger.info("Entrenando el modelo final con %d registros", len(X))
    pipeline = build_pipeline(config).fit(X, y)
    metadata = {
        "version": __version__,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_train_final": len(X),
        "n_test": len(X_test),
        "test_metrics": metrics,
        "data_sha256": file_fingerprint(data_path),
        "config": {
            "data": config.data,
            "features": config.features,
            "model": config.model,
            "training": config.training,
        },
    }
    model = PriceRangeModel(
        pipeline=pipeline,
        labels=config.labels,
        input_columns=config.input_columns,
        id_column=config.data["id_column"],
        target_column=target_column,
        metadata=metadata,
    )
    return model, metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Entrena el clasificador de rango de precio.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Archivo de configuración")
    parser.add_argument("--data", help="CSV de entrenamiento (por defecto, el de la configuración)")
    parser.add_argument("--model", help="Ruta del artefacto (por defecto, la de la configuración)")
    parser.add_argument("--metrics", help="JSON de métricas (por defecto, el de la configuración)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_config(args.config)
    model, metadata = train(config, args.data or config.paths["train_data"])

    model_path = Path(args.model or config.paths["model"])
    model.save(model_path)
    metrics_path = Path(args.metrics or config.paths["metrics"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Modelo guardado en %s", model_path)
    logger.info("Métricas de prueba: %s", metadata["test_metrics"])


if __name__ == "__main__":
    main()
