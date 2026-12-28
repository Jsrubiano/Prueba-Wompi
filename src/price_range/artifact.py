"""Artefacto desplegable: pipeline entrenado, etiquetas y metadatos."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


@dataclass
class PriceRangeModel:
    pipeline: Pipeline
    labels: list[str]
    input_columns: list[str]
    id_column: str
    target_column: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict(self, listings: pd.DataFrame, with_confidence: bool = False) -> pd.DataFrame:
        """Devuelve uid y clase predicha; opcionalmente, la probabilidad de esa clase."""
        output = listings[[self.id_column]].copy()
        if listings.empty:
            output[self.target_column] = pd.Series(dtype=object)
            if with_confidence:
                output["confidence"] = pd.Series(dtype=float)
            return output
        probabilities = self.pipeline.predict_proba(listings[self.input_columns])
        codes = self.pipeline.classes_[probabilities.argmax(axis=1)]
        output[self.target_column] = [self.labels[code] for code in codes]
        if with_confidence:
            output["confidence"] = probabilities.max(axis=1).round(4)
        return output

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> "PriceRangeModel":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"No existe el modelo: {path}. Entrénalo primero.")
        return joblib.load(path)
