"""Transformadores de variables compatibles con scikit-learn."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_is_fitted

from price_range.cleaning import clean_listings
from price_range.text import extract_living_area, is_auto_generated

EARTH_RADIUS_KM = 6371.0
# Evita que un vecino casi idéntico acapare todo el peso.
_DISTANCE_SMOOTHING_KM = 0.1
_BOOLEAN_VALUES = {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0}


def haversine_km(
    latitude: pd.Series, longitude: pd.Series, center_latitude: float, center_longitude: float
) -> pd.Series:
    lat, lon = np.radians(latitude), np.radians(longitude)
    lat0, lon0 = np.radians(center_latitude), np.radians(center_longitude)
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


class ListingFeatures(TransformerMixin, BaseEstimator):
    """Corrige datos, limpia tipos y deriva variables que dependen solo de cada registro.

    Los valores ausentes o ilegibles quedan en NaN, que el modelo maneja de forma nativa.
    """

    def __init__(self, numeric, boolean, home_type, text, living_area_range, city_center, cleaning):
        self.numeric = numeric
        self.boolean = boolean
        self.home_type = home_type
        self.text = text
        self.living_area_range = living_area_range
        self.city_center = city_center
        self.cleaning = cleaning

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = clean_listings(X, **self.cleaning)
        features = pd.DataFrame(index=X.index)
        for column in self.numeric:
            features[column] = pd.to_numeric(X[column], errors="coerce").astype(float)
        for column in self.boolean:
            as_text = X[column].astype(str).str.strip().str.lower()
            features[column] = as_text.map(_BOOLEAN_VALUES).astype(float)
        features[self.home_type] = X[self.home_type].fillna("missing").astype(str)

        text = X[self.text].fillna("").astype(str)
        features["living_area"] = extract_living_area(text, *self.living_area_range)
        features["description_length"] = text.str.len().astype(float)
        features["is_auto_description"] = is_auto_generated(text)
        features["distance_to_center_km"] = haversine_km(
            features["latitude"],
            features["longitude"],
            self.city_center["latitude"],
            self.city_center["longitude"],
        )
        if {"numOfBathrooms", "numOfBedrooms"} <= set(features.columns):
            features["total_rooms"] = features["numOfBathrooms"] + features["numOfBedrooms"]
        return features


class NeighborhoodPriceLevel(TransformerMixin, BaseEstimator):
    """Agrega el nivel de precio promedio de los inmuebles de entrenamiento más cercanos.

    Usa la variable objetivo, así que en entrenamiento se calcula por fuera de cada fold
    (``fit_transform``): ningún registro ve su propio precio. En inferencia (``transform``)
    se consultan todos los inmuebles de entrenamiento.
    """

    output_column = "neighborhood_price_level"

    def __init__(self, n_neighbors=15, n_splits=5, random_state=None):
        self.n_neighbors = n_neighbors
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y):
        coordinates, valid = self._coordinates(X)
        self.target_ = np.asarray(y, dtype=float)[valid]
        self.index_ = NearestNeighbors(
            n_neighbors=min(self.n_neighbors, len(self.target_)),
            metric="haversine",
            algorithm="ball_tree",
        ).fit(coordinates[valid])
        return self

    def transform(self, X):
        check_is_fitted(self, "index_")
        return X.assign(**{self.output_column: self._price_level(X)})

    def fit_transform(self, X, y):
        y = np.asarray(y, dtype=float)
        level = np.full(len(X), np.nan)
        folds = KFold(self.n_splits, shuffle=True, random_state=self.random_state)
        for reference, held_out in folds.split(X):
            self.fit(X.iloc[reference], y[reference])
            level[held_out] = self._price_level(X.iloc[held_out])
        self.fit(X, y)
        return X.assign(**{self.output_column: level})

    def _price_level(self, X):
        coordinates, valid = self._coordinates(X)
        level = np.full(len(X), np.nan)
        if valid.any():
            distance, neighbor = self.index_.kneighbors(coordinates[valid])
            weight = 1 / (distance * EARTH_RADIUS_KM + _DISTANCE_SMOOTHING_KM)
            level[valid] = (self.target_[neighbor] * weight).sum(axis=1) / weight.sum(axis=1)
        return level

    @staticmethod
    def _coordinates(X):
        coordinates = np.radians(X[["latitude", "longitude"]].to_numpy(dtype=float))
        return coordinates, np.isfinite(coordinates).all(axis=1)
