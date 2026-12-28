"""Lectura y validación de la configuración."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("config/config.yaml")
# Con ellas se calculan la distancia al centro y el precio de los vecinos.
REQUIRED_COLUMNS = ("latitude", "longitude")
REQUIRED_KEYS = {
    "paths": ("train_data", "model", "metrics"),
    "data": ("id_column", "target_column", "labels"),
    "features": (
        "numeric",
        "boolean",
        "home_type",
        "home_type_min_count",
        "text",
        "living_area_range",
        "city_center",
        "cleaning",
        "neighborhood",
    ),
    "training": ("test_size", "random_state"),
}
# Claves exactas de cada grupo: una que falte o esté mal escrita no pasa en silencio.
FEATURE_GROUP_KEYS = {
    "city_center": {"latitude", "longitude"},
    "cleaning": {"max_lot_acres", "min_house_lot_sqft"},
    "neighborhood": {"n_neighbors", "n_splits"},
}


@dataclass(frozen=True)
class Config:
    paths: dict[str, str]
    data: dict[str, Any]
    features: dict[str, Any]
    model: dict[str, Any]
    training: dict[str, Any]

    @property
    def labels(self) -> list[str]:
        return self.data["labels"]

    @property
    def input_columns(self) -> list[str]:
        """Columnas que el modelo necesita para predecir."""
        features = self.features
        return [
            *features["numeric"],
            *features["boolean"],
            features["home_type"],
            features["text"],
        ]


def validate(config: Config) -> None:
    """Detiene la ejecución con un mensaje claro si la configuración no es válida."""
    absent = [
        f"{section}.{key}"
        for section, keys in REQUIRED_KEYS.items()
        for key in keys
        if (getattr(config, section) or {}).get(key) is None
    ]
    if absent:
        raise ValueError(f"Configuración inválida: faltan {absent}")

    problems = []
    if not config.model:
        problems.append("la sección model está vacía")
    for group, keys in FEATURE_GROUP_KEYS.items():
        if set(config.features[group]) != keys:
            problems.append(f"features.{group} debe tener exactamente {sorted(keys)}")
    if config.data["target_column"] in config.input_columns:
        problems.append("features no puede incluir la variable objetivo")
    if len(set(config.input_columns)) != len(config.input_columns):
        problems.append("features tiene columnas repetidas")
    missing = [name for name in REQUIRED_COLUMNS if name not in config.features["numeric"]]
    if missing:
        problems.append(f"features.numeric debe incluir {missing}")
    if len(config.labels) < 2 or len(set(config.labels)) != len(config.labels):
        problems.append("data.labels debe tener al menos dos clases, sin repetir")
    minimum, maximum = config.features["living_area_range"]
    if minimum >= maximum:
        problems.append("features.living_area_range debe ir de menor a mayor")
    if not 0 < config.training["test_size"] < 1:
        problems.append("training.test_size debe estar entre 0 y 1")
    if problems:
        raise ValueError("Configuración inválida: " + "; ".join(problems))


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el archivo de configuración: {path}")
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        config = Config(**content)
        validate(config)
    except TypeError as error:
        raise ValueError(f"Secciones inválidas en {path}: {error}") from error
    return config
