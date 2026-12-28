"""Construcción del pipeline de variables y modelo a partir de la configuración."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from price_range.config import Config
from price_range.features import ListingFeatures, NeighborhoodPriceLevel


def build_feature_steps(config: Config) -> list[tuple]:
    features = config.features
    seed = config.training["random_state"]
    home_type = OneHotEncoder(
        min_frequency=features["home_type_min_count"],
        handle_unknown="infrequent_if_exist",
        sparse_output=False,
    )
    encoder = ColumnTransformer(
        [("home_type", home_type, [features["home_type"]])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return [
        (
            "listing",
            ListingFeatures(
                numeric=features["numeric"],
                boolean=features["boolean"],
                home_type=features["home_type"],
                text=features["text"],
                living_area_range=features["living_area_range"],
                city_center=features["city_center"],
                cleaning=features["cleaning"],
            ),
        ),
        ("neighborhood", NeighborhoodPriceLevel(**features["neighborhood"], random_state=seed)),
        ("encode", encoder),
    ]


def build_pipeline(config: Config) -> Pipeline:
    """Pipeline completo: del registro crudo a la clase (entero ordenado)."""
    allowed = set(HistGradientBoostingClassifier().get_params()) - {
        "early_stopping",
        "random_state",
    }
    invalid = sorted(set(config.model) - allowed)
    if invalid:
        raise ValueError(f"La sección model tiene claves desconocidas o fijas: {invalid}")
    model = HistGradientBoostingClassifier(
        **config.model, early_stopping=False, random_state=config.training["random_state"]
    )
    return Pipeline([*build_feature_steps(config), ("model", model)])
