"""Extracción de información estructurada desde el texto del anuncio."""

import re

import numpy as np
import pandas as pd

# "2,059 sq ft", "1898 sqft", "3300 square feet".
_AREA = re.compile(
    r"(?<![\d.,])(\d{1,2},\d{3}|\d{3,5})\s*(?:\+/?-?|\+)?\s*"
    r"(?:sq\.?\s*-?(?:ft|feet|foot)\b\.?|sqft\b|square\s*-?(?:feet|foot|ft)\b|s\.?f\.?\b)",
    re.IGNORECASE,
)
# Si una de estas palabras sigue de cerca al número, el área no es la de la casa principal
# ("12,397 SF lot", "900 sf deck", "~500 sq ft guest house").
_NOT_THE_HOUSE = re.compile(
    r"^[\s-]*(?:(?!and\b|with\b|on\b|w/)[\w'-]+\s+){0,3}?(?:lots?|acres?|yard|backyard|deck|patio|porch|garage|carport|barn"
    r"|studio|guest\w*|casita|apartment|addition|workshop|shop|shed|flex|suite|attic|room)\b",
    re.IGNORECASE,
)
_CONTEXT_CHARS = 45
# Plantillas "the square foot and stories are 2190, 2".
_AREA_STORIES = re.compile(r"square foot and stories are (\d{3,5}),\s*(\d)", re.IGNORECASE)
_AUTO_TEMPLATE = re.compile(r"\bis a .{3,40} that contains\b", re.IGNORECASE)


def extract_living_area(text: pd.Series, minimum: float, maximum: float) -> pd.Series:
    """Área construida (pies cuadrados) mencionada en el anuncio; NaN si no aparece.

    Entre las menciones plausibles que no son de un lote o un anexo se toma la mayor, porque
    el área de la casa principal supera a la de sus partes.
    """

    def main_area(value: str) -> float:
        special = _AREA_STORIES.search(value)
        if special:
            candidates = [special.group(1)]
        else:
            candidates = [
                match.group(1)
                for match in _AREA.finditer(value)
                if not _NOT_THE_HOUSE.match(value[match.end() : match.end() + _CONTEXT_CHARS])
            ]
        areas = [float(raw.replace(",", "")) for raw in candidates]
        return max((area for area in areas if minimum <= area <= maximum), default=np.nan)

    return text.map(main_area).astype(float)


def is_auto_generated(text: pd.Series) -> pd.Series:
    """Anuncios de plantilla ("... is a single family home that contains ...")."""
    return text.str.contains(_AUTO_TEMPLATE).astype(float)
