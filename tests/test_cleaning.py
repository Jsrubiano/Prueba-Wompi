import numpy as np
import pandas as pd
import pytest

from price_range.cleaning import clean_listings


def _clean(lot=8000.0, garage=2, home_type="Single Family", text=""):
    row = {
        "lotSizeSqFt": lot,
        "garageSpaces": garage,
        "homeType": home_type,
        "description": text,
    }
    return clean_listings(pd.DataFrame([row])).iloc[0]


@pytest.mark.parametrize(
    ("lot", "home_type", "is_missing"),
    [
        (31 * 43_560, "Single Family", True),
        (29 * 43_560, "Single Family", False),
        (199, "Single Family", True),
        (200, "Single Family", False),
        (100, "Condo", False),
    ],
)
def test_impossible_lots_become_missing(lot, home_type, is_missing):
    assert np.isnan(_clean(lot=lot, home_type=home_type)["lotSizeSqFt"]) == is_missing


@pytest.mark.parametrize(
    ("garage", "text", "expected"),
    [
        (0, "Oversized 3-car garage", 3),
        (0, "rare two car attached garage", 2),
        (np.nan, "2 car garage", 2),
        (1, "3 car garage", 1),
        (0, "Lovely home", 0),
    ],
)
def test_garage_is_completed_only_when_missing(garage, text, expected):
    assert _clean(garage=garage, text=text)["garageSpaces"] == expected


def test_input_is_not_modified():
    listings = pd.DataFrame(
        {
            "lotSizeSqFt": [1e9],
            "garageSpaces": [0],
            "homeType": ["Condo"],
            "description": ["2 car garage"],
        }
    )
    original = listings.copy()
    clean_listings(listings)
    pd.testing.assert_frame_equal(listings, original)
