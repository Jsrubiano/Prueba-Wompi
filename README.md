# Rango de precio de inmuebles

## 1. Problema y solución

Una plataforma inmobiliaria recibe cada semana un lote de inmuebles y necesita estimar en qué rango de precio se venderá cada uno (`priceRange`, 5 rangos). Con esa estimación decide cuáles revisar en detalle.

La solución es un pipeline de scikit-learn que va del CSV crudo a la predicción:

1. **Corrección de datos:** los lotes inverosímiles (más de 30 acres, o casas con menos de 200 pies²) pasan a dato faltante, y los garajes en 0 o vacíos se completan cuando el anuncio menciona el número. Se aplica igual al entrenar y al predecir.
2. **Variables del registro:** columnas originales (sin `city`), distancia al centro, total de baños y habitaciones, y tres datos del anuncio: área construida, longitud y si es de plantilla.
3. **Precio de los vecinos:** nivel de precio de los 25 inmuebles de entrenamiento más cercanos. Durante el entrenamiento ningún registro ve su propio precio.
4. **Modelo:** *gradient boosting* por histogramas (`HistGradientBoostingClassifier`).

Resultados en el 20 % de prueba (1.998 inmuebles):

| Métrica | Valor |
| :-- | --: |
| Macro F1 | 0,66 (IC 95 %: 0,64 a 0,68) |
| Acierto | 0,65 |
| Kappa cuadrático | 0,85 |
| A máximo un rango del real | 96 % |

En validación cruzada, el modelo obtiene un macro F1 de 0,64. Una regresión logística llega a 0,61, y predecir siempre el rango más común, a 0,08.

**Por qué este modelo:** superó a Random Forest en 12 de 15 folds. Una versión ordinal quedó empatada, así que se eligió la más simple de mantener.

**Cómo usar la predicción:** revisar en detalle los inmuebles con confianza menor a 0,5 (el 23 %) y todos los de zonas sin historial. Entre los de confianza mayor se acierta el rango exacto en cerca del 70 % de los casos (71 % en prueba, 69 % en validación cruzada). El 0,5 es un punto de partida, por ajustar con el negocio.

La experimentación y las decisiones están en [`notebooks/01_experimentacion.ipynb`](notebooks/01_experimentacion.ipynb), y la revisión de los datos, en [`notebooks/02_consistencia_datos.ipynb`](notebooks/02_consistencia_datos.ipynb). El diseño del sistema en producción (Parte 2) está en [`docs/arquitectura.pdf`](docs/arquitectura.pdf).

```
config/config.yaml     Rutas, variables, hiperparámetros y semilla
data/                  Aquí va challenge_train.csv (no se versiona)
docs/arquitectura.pdf  Diagrama de la Parte 2
models/                Modelo, sus metadatos (metrics.json) y tabla de experimentos
notebooks/             Experimentación y revisión de los datos, ejecutadas
src/price_range/
  config.py            Lectura de la configuración
  data.py              Lectura y validación del CSV
  cleaning.py          Corrección de datos inconsistentes (lotes y garajes)
  text.py              Extracción desde el texto del anuncio
  features.py          Transformadores de variables
  pipeline.py          Ensamble de variables y modelo
  evaluation.py        Métricas
  artifact.py          Modelo desplegable: predecir, guardar y cargar
  train.py, predict.py Comandos
tests/                 Pruebas automáticas
```

## 2. Entorno de ejecución

- Python 3.12
- Gestor de dependencias: [uv](https://docs.astral.sh/uv/getting-started/installation/), con versiones fijas en `uv.lock`

Desde la raíz del repositorio:

```bash
uv sync
```

uv descarga Python 3.12 si no está instalado. Si el comando `uv` no se reconoce en Windows, instálalo con `python -m pip install uv` y usa `python -m uv` en su lugar. Todos los comandos se ejecutan desde la raíz.

Para abrir los notebooks, con el CSV en su ruta (sección 5):

```bash
uv run jupyter lab
```

Si `uv sync` falla con una dependencia de los notebooks (por ejemplo, `rasterio` en macOS 14 o anterior), usa `uv sync --no-dev` y reemplaza `uv run` por `uv run --no-dev`. Basta para entrenar y predecir.

Sin uv, con Python 3.12 y dentro de un entorno virtual (`python -m venv .venv`, y activarlo): `pip install .` permite entrenar y predecir quitando `uv run` de los comandos. No instala las versiones exactas de `uv.lock`, ni pytest, ni Jupyter.

## 3. Entrenar

Con `challenge_train.csv` en su ruta (sección 5):

```bash
uv run python -m price_range.train
```

El comando valida los datos, mide el desempeño en el 20 % de prueba, reentrena con todos los registros y escribe `models/model.joblib` y `models/metrics.json`. Tarda menos de un minuto.

`metrics.json` permite saber de dónde salió cada modelo: guarda las métricas, la fecha, la configuración de los datos y del modelo, y una huella (SHA-256) del CSV de entrenamiento, que cambia si cambian los datos. La comparación de todos los modelos probados está en `models/experimentos.csv`; la genera el notebook.

En `config/config.yaml` se cambian las variables numéricas, los límites para corregir lotes, los hiperparámetros, la semilla y las rutas, sin tocar el código. Hay dos límites: `latitude` y `longitude` son obligatorias, porque con ellas se calcula el precio de los vecinos, y cambiar de familia de modelo exige editar `pipeline.py`. Una configuración inválida detiene el comando con un mensaje claro. También se pueden indicar rutas con `--data`, `--model`, `--metrics` y `--config`.

## 4. Generar inferencias

El modelo entrenado ya viene en `models/`, así que no hace falta entrenar antes:

```bash
uv run python -m price_range.predict --input ruta/entrada.csv --output ruta/salida.csv
```

La entrada tiene el esquema de `challenge_train.csv` sin `priceRange`. La salida tiene dos columnas, `uid` y `priceRange`, en el mismo orden de la entrada. Con `--with-confidence` se agrega `confidence`, la probabilidad de la clase predicha, útil para decidir qué revisar.

**Si pruebas con el mismo `challenge_train.csv`,** el acierto sale más alto, cerca de 0,80, porque el modelo final se entrenó con todos esos registros. El desempeño esperado con inmuebles nuevos es el de la sección 1.

Si falta una columna que usa el modelo o hay un `uid` vacío, el comando se detiene e indica el problema. Los demás valores nulos o ilegibles y las categorías nuevas no lo detienen.

El modelo se guarda con `joblib`, que puede ejecutar código al cargar un archivo: usa `--model` solo con modelos de origen confiable.

Pruebas automáticas:

```bash
uv run pytest
```

## 5. Ubicación de los datos

```
data/challenge_train.csv
```

El archivo no está en el repositorio y `.gitignore` evita subirlo. El modelo sí guarda las coordenadas y el rango de precio de los inmuebles de entrenamiento, porque los necesita para calcular el precio de los vecinos.

## 6. Declaración de uso de IA generativa

Durante el desarrollo de esta solución utilicé herramientas de IA generativa como apoyo en el análisis, la experimentación y el desarrollo de software.

**Herramientas utilizadas**
- Claude (Anthropic)

**Tipo de uso**
Se utilizaron para explorar alternativas metodológicas, generar el código y las pruebas automatizadas, ejecutar los experimentos, revisar componentes de la solución y redactar el notebook, la documentación técnica y el diagrama.

**Flujo de trabajo**

A partir del enunciado, los datos y el diccionario proporcionados, se exploraron diferentes alternativas de análisis, ingeniería de variables y modelado. Las herramientas de IA se utilizaron como apoyo para acelerar la implementación y contrastar enfoques.

Los resultados experimentales sirvieron como base para evaluar las alternativas y consolidar la solución final, considerando el desempeño predictivo, la consistencia metodológica y la complejidad de mantenimiento.


**Responsabilidad y revisión**

La solución fue revisada considerando sus decisiones metodológicas, resultados, posibles riesgos de fuga de información y limitaciones.

El uso de estas herramientas no sustituye la validación técnica: los resultados, el código y los supuestos se pueden explicar, reproducir y verificar ejecutando el proyecto.

## 7. Supuestos, limitaciones y retos

**Supuestos**
- Los inmuebles nuevos se parecen a los históricos y están, en su mayoría, en zonas conocidas.
- Todos los rangos importan por igual; por eso se optimiza macro F1.
- El anuncio existe en el momento de predecir. Los montos en dólares del texto no se usan, porque a veces son el precio de venta.

**Limitaciones**
- **No hay fechas** de publicación ni de venta. No se puede medir la tendencia del mercado ni validar en el tiempo.
- **Zonas nuevas:** al dejar zonas completas por fuera, el macro F1 en validación cruzada baja de 0,64 a 0,52.
- **Rango más barato:** en la prueba solo se identifica el 54 %; el resto se estima en un rango superior.
- **Garajes:** `garageSpaces` = 0 no siempre significa que no haya garaje; a menudo parece un dato ausente. Solo se puede completar cuando el anuncio lo menciona.
- **Área construida:** solo aparece en el 26 % de los anuncios.
- **Tipos poco frecuentes:** en inmuebles distintos a casa unifamiliar el acierto en la prueba es 59 %, con pocos casos (105).

**Retos**
- Extraer del texto el área de la casa sin confundirla con la del lote, la terraza o un anexo.
- Usar el precio de los vecinos sin filtrar la respuesta al entrenamiento.
- Decidir cuándo parar: las mezclas de modelos ganaban 0,4 puntos de macro F1 o menos y obligaban a mantener dos modelos.

## 8. Próximos pasos

1. Pedir a la plataforma el área construida y las fechas de publicación y venta.
2. Validar en el tiempo: entrenar con el pasado y probar con lo más reciente.
3. Ajustar con el negocio el umbral de confianza de 0,5, según la capacidad del equipo y el costo de cada error.
4. Marcar para revisión los inmuebles lejanos a los datos de entrenamiento.
5. Implementar el monitoreo del diagrama y la ejecución automática de pruebas en cada cambio.
6. Registrar los experimentos y las versiones del modelo en MLflow. Con pocos experimentos y una sola persona basta una tabla; con reentrenamientos periódicos y un equipo, no.
