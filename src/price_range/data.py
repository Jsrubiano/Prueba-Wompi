"""Lectura y validación de los datos de entrada."""

import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError, ParserError

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Los datos no cumplen el esquema esperado."""


def read_listings(
    path: str | Path, required_columns: Iterable[str], id_column: str
) -> pd.DataFrame:
    """Lee un CSV de inmuebles y verifica columnas e identificador."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el archivo de datos: {path}")
    try:
        # El identificador se lee como texto para devolverlo idéntico (por ejemplo, 001748).
        listings = pd.read_csv(path, dtype={id_column: str})
    except (EmptyDataError, ParserError, UnicodeDecodeError) as error:
        raise DataValidationError(
            f"No se pudo leer {path}: se espera un CSV en UTF-8 separado por comas ({error})"
        ) from error

    missing = [name for name in [id_column, *required_columns] if name not in listings.columns]
    if missing:
        hint = " ¿Está separado por punto y coma?" if len(listings.columns) == 1 else ""
        raise DataValidationError(f"Faltan columnas en {path}: {missing}.{hint}")
    if listings[id_column].isna().any():
        raise DataValidationError(f"Hay registros sin {id_column} en {path}")
    duplicated = int(listings[id_column].duplicated().sum())
    if duplicated:
        logger.warning("%d registros repiten %s", duplicated, id_column)
    logger.info("Leídos %d registros de %s", len(listings), path)
    return listings


def encode_target(target: pd.Series, labels: list[str]) -> np.ndarray:
    """Convierte los rangos en enteros ordenados (0 = más barato)."""
    unknown = sorted(set(target.dropna().unique()) - set(labels))
    if unknown or target.isna().any():
        raise DataValidationError(
            f"Variable objetivo inválida. Clases desconocidas: {unknown}; "
            f"nulos: {int(target.isna().sum())}"
        )
    return target.map({label: code for code, label in enumerate(labels)}).to_numpy(dtype=int)
