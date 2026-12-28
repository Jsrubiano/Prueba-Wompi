"""Inferencia batch: python -m price_range.predict --input lote.csv --output predicciones.csv"""

import argparse
import logging
from pathlib import Path

from price_range.artifact import PriceRangeModel
from price_range.config import DEFAULT_CONFIG_PATH, load_config
from price_range.data import read_listings

logger = logging.getLogger(__name__)


def predict_file(
    input_path: str | Path,
    output_path: str | Path,
    model_path: str | Path,
    with_confidence: bool = False,
) -> None:
    model = PriceRangeModel.load(model_path)
    listings = read_listings(input_path, model.input_columns, model.id_column)
    predictions = model.predict(listings, with_confidence=with_confidence)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    logger.info("Escritas %d predicciones en %s", len(predictions), output_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predice el rango de precio de un lote.")
    parser.add_argument("--input", required=True, help="CSV de entrada (sin priceRange)")
    parser.add_argument("--output", required=True, help="CSV de salida")
    parser.add_argument("--model", help="Artefacto (por defecto, el de la configuración)")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Archivo de configuración")
    parser.add_argument(
        "--with-confidence",
        action="store_true",
        help="Agrega la probabilidad de la clase predicha",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    model_path = args.model or load_config(args.config).paths["model"]
    predict_file(args.input, args.output, model_path, args.with_confidence)


if __name__ == "__main__":
    main()
