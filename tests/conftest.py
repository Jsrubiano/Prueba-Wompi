import numpy as np
import pandas as pd
import pytest

from price_range.config import load_config


@pytest.fixture
def config():
    return load_config("config/config.yaml")


@pytest.fixture
def listings(config):
    """Datos sintéticos con el esquema del reto: el precio sube hacia el oeste."""
    rng = np.random.default_rng(0)
    n = 400
    longitude = rng.uniform(-98.0, -97.6, n)
    position = np.clip(((-97.6 - longitude) / 0.4 * 5).astype(int), 0, 4)
    return pd.DataFrame(
        {
            "uid": np.arange(n),
            "city": "austin",
            "description": ["Home with 1,850 sq ft on a 9,000 SF lot"] * n,
            "homeType": rng.choice(["Single Family", "Condo"], n),
            "latitude": rng.uniform(30.1, 30.5, n),
            "longitude": longitude,
            "garageSpaces": rng.integers(0, 3, n),
            "hasSpa": rng.choice([True, False], n),
            "yearBuilt": rng.integers(1950, 2020, n),
            "numOfPatioAndPorchFeatures": rng.integers(0, 3, n),
            "lotSizeSqFt": rng.uniform(3000, 20000, n),
            "avgSchoolRating": rng.uniform(3, 9, n),
            "MedianStudentsPerTeacher": rng.integers(10, 19, n),
            "numOfBathrooms": rng.integers(1, 5, n).astype(float),
            "numOfBedrooms": rng.integers(1, 6, n),
            "priceRange": [config.labels[code] for code in position],
        }
    )
