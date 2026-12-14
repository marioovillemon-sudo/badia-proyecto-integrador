# Sentimiento de reseñas de e-commerce (Olist) con clima y retrasos

Proyecto integrador de Programación de IA. Clasifica reseñas de clientes como
positivas o negativas con una red Keras que se ejecuta en el navegador con
TensorFlow.js, y analiza la relación entre clima, retraso de entrega y puntuación.

> README en construcción: instalación, comandos y diagrama Mermaid se completan al final.

## Entorno (Windows)

```bash
conda env create -f environment.yml   # crea ia_proyecto_final (Python 3.11, solo conda-forge)
conda activate ia_proyecto_final
python scripts/diagnostico_hardware.py
```

`tensorflowjs` **no** está en `requirements.txt`: en Windows nativo no se puede
importar (depende de `tensorflow_decision_forests`) y en Colab es incompatible con
TF 2.22. El modelo se exporta a la web a mano con `src/modelos/exportacion.py`
(arquitectura, pesos y vocabulario en JSON) y se reconstruye en `web/app.js`.

## Datos

1. Descarga *Brazilian E-Commerce Public Dataset by Olist* de Kaggle y descomprime
   los 9 CSV en `data/raw/` (git los ignora).
2. Meteo de Open-Meteo (27 estados, una petición por estado):
   `python -m src.ingesta.cliente_api`
3. ETL: `python -m src.procesamiento.etl_pipeline`

`data/sample_data.parquet` es una muestra estratificada de 500 reseñas del dataset
del modelo, incluida en el repo para poder probar sin descargar nada.

## Web (inferencia en el navegador)

```bash
cd web
python -m http.server 8000
```

Abre http://localhost:8000 en el navegador.

> **No funciona abriendo `index.html` con doble clic** (`file://`): el navegador
> bloquea el `fetch` de `modelo/modelo.json`. Hace falta servirla con un servidor
> local como el de arriba.

- TensorFlow.js 4.22.0 está copiado en `web/vendor/tf.min.js`, así que la web funciona
  **sin internet**. Si esa copia faltara, se carga del CDN de jsDelivr.
- `web/modelo/modelo.json` lo genera `python -m src.modelos.entrenamiento`.
- El *Panel técnico* (plegado) muestra backend, latencia, `tf.memory().numTensors`,
  un botón para estresar la memoria y la verificación Python vs navegador.

## Fuentes y licencias

- **Olist**: *Brazilian E-Commerce Public Dataset by Olist*, publicado por Olist en
  Kaggle (https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) bajo licencia
  **CC BY-NC-SA 4.0**. `data/sample_data.parquet` es una obra derivada de ese dataset
  y se distribuye bajo la **misma licencia CC BY-NC-SA 4.0**
  (https://creativecommons.org/licenses/by-nc-sa/4.0/): uso no comercial, con
  atribución a Olist y compartiendo bajo la misma licencia.
- **TensorFlow.js** 4.22.0 (`web/vendor/tf.min.js`): Google LLC, licencia Apache 2.0.
- **Meteo**: Open-Meteo Historical Weather API (https://open-meteo.com/), datos bajo
  CC BY 4.0.
