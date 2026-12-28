"""Corrección de datos inconsistentes. Se aplica igual al entrenar y al predecir."""

import re

import pandas as pd

SQFT_PER_ACRE = 43_560
# Valores por defecto para explorar los datos. El modelo usa los de config.yaml.
MAX_LOT_ACRES = 30
MIN_HOUSE_LOT_SQFT = 200

_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_GARAGE = re.compile(
    r"(?<![\d.,/&-])(\d+(?:\.\d+)?|one|two|three|four|five|six)[- ]?car\s+"
    r"(?:attached |detached |tandem |oversized |side[- ]entry )?(?:garage|gar\b)",
    re.IGNORECASE,
)


def clean_listings(
    listings: pd.DataFrame,
    max_lot_acres: float = MAX_LOT_ACRES,
    min_house_lot_sqft: float = MIN_HOUSE_LOT_SQFT,
) -> pd.DataFrame:
    """Devuelve una copia corregida; lo que no se puede corregir queda como dato faltante.

    Cada regla se aplica solo si sus columnas están presentes.
    """
    clean = listings.copy()
    if {"lotSizeSqFt", "homeType"} <= set(clean.columns):
        clean["lotSizeSqFt"] = _clean_lot(clean, max_lot_acres, min_house_lot_sqft)
    if {"garageSpaces", "description"} <= set(clean.columns):
        clean["garageSpaces"] = _clean_garage(clean)
    return clean


def _clean_lot(
    listings: pd.DataFrame, max_lot_acres: float, min_house_lot_sqft: float
) -> pd.Series:
    """Quita los lotes demasiado grandes y los demasiado pequeños para una casa."""
    lot = pd.to_numeric(listings["lotSizeSqFt"], errors="coerce")
    too_big = lot > max_lot_acres * SQFT_PER_ACRE
    too_small = (listings["homeType"] == "Single Family") & (lot < min_house_lot_sqft)
    return lot.mask(too_big | too_small)


def _clean_garage(listings: pd.DataFrame) -> pd.Series:
    """Completa los garajes en 0 o vacíos con el número que menciona el anuncio."""
    garage = pd.to_numeric(listings["garageSpaces"], errors="coerce").astype(float)
    text = listings["description"].fillna("").astype(str)
    mentioned = text.str.extract(_GARAGE)[0].str.lower()
    mentioned = pd.to_numeric(mentioned.map(lambda v: _WORDS.get(v, v)), errors="coerce")
    missing = garage.isna() | (garage == 0)
    return garage.mask(missing & mentioned.notna(), mentioned)
