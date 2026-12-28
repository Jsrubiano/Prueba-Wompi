import numpy as np
import pandas as pd
import pytest

from price_range.features import ListingFeatures, NeighborhoodPriceLevel, haversine_km
from price_range.pipeline import build_pipeline
from price_range.text import extract_living_area, is_auto_generated


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a single family home that contains 2,059 sq ft and was built in 1997", 2059),
        ("Amazing home with 3300+sf and room", 3300),
        ("1163 sqft, with lot size of 5,493 sqft lot", 1163),
        ("on a 5,000 sq. ft. lot", np.nan),
        ("expansive 750 sf rooftop deck", np.nan),
        ("the square foot and stories are 2190, 2", 2190),
        ("priced at 194990.00", np.nan),
        ("", np.nan),
    ],
)
def test_extract_living_area(text, expected):
    result = extract_living_area(pd.Series([text]), 500, 15000).iloc[0]
    assert result == expected or (np.isnan(result) and np.isnan(expected))


def test_haversine_known_distance():
    """Un grado de latitud mide cerca de 111,2 km."""
    assert haversine_km(30.0, -97.0, 31.0, -97.0) == pytest.approx(111.2, abs=0.1)


def test_boolean_values_are_read_in_any_format(config, listings):
    keys = (
        "numeric",
        "boolean",
        "home_type",
        "text",
        "living_area_range",
        "city_center",
        "cleaning",
    )
    transformer = ListingFeatures(**{key: config.features[key] for key in keys})
    batch = listings.head(5).assign(hasSpa=[True, "false", "TRUE", 1, None])
    result = transformer.fit_transform(batch)["hasSpa"]
    assert result.tolist()[:4] == [1, 0, 1, 1] and np.isnan(result.iloc[4])


def test_auto_generated_description():
    texts = pd.Series(["It is a condo that contains 900 sq ft", "Lovely home"])
    assert is_auto_generated(texts).tolist() == [1.0, 0.0]


def test_neighborhood_level_never_uses_own_target():
    """Con un precio atípico rodeado de precios 0, su propia variable no debe reflejarlo."""
    n = 50
    X = pd.DataFrame({"latitude": 30 + np.arange(n) * 1e-4, "longitude": -97.0})
    y = np.zeros(n)
    y[25] = 4
    encoder = NeighborhoodPriceLevel(n_neighbors=3, n_splits=5, random_state=0)
    assert encoder.fit_transform(X, y)[encoder.output_column].iloc[25] == 0
    assert encoder.transform(X)[encoder.output_column].iloc[25] > 0


def test_neighborhood_level_tolerates_missing_coordinates():
    X = pd.DataFrame({"latitude": [30.0, 30.1, 30.2], "longitude": [-97.0] * 3})
    encoder = NeighborhoodPriceLevel(n_neighbors=2).fit(X, np.array([0, 1, 2]))
    result = encoder.transform(pd.DataFrame({"latitude": [np.nan, 30.0], "longitude": [-97.0] * 2}))
    assert result[encoder.output_column].isna().tolist() == [True, False]


def test_cleaning_runs_inside_the_pipeline_with_config_limits(config, listings):
    """Si alguien quita la limpieza del pipeline o ignora config.yaml, esta prueba falla."""
    batch = listings.head(2).assign(
        homeType="Condo",
        lotSizeSqFt=[31 * 43_560, 9 * 43_560],
        garageSpaces=0,
        description="3-car garage",
    )
    result = build_pipeline(config).named_steps["listing"].fit_transform(batch)
    assert result["lotSizeSqFt"].isna().tolist() == [True, False]
    assert result["garageSpaces"].tolist() == [3, 3]

    config.features["cleaning"]["max_lot_acres"] = 5
    stricter = build_pipeline(config).named_steps["listing"].fit_transform(batch)
    assert stricter["lotSizeSqFt"].isna().all()
