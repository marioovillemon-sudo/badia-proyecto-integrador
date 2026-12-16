# Sentimiento de reseñas de e-commerce (Olist) con clima y retrasos

Proyecto integrador de Programación de IA (Máster IA y Big Data).

Clasifica reseñas de clientes brasileños (en portugués) como **positivas o negativas**
con una red Keras propia que luego se ejecuta **en el navegador** con TensorFlow.js.
Además, el ETL cruza cada pedido con la **meteo del estado del cliente** (Open-Meteo)
para analizar la relación entre lluvia, retraso de entrega y puntuación.

- **Datos reales**: *Brazilian E-Commerce Public Dataset by Olist* (Kaggle),
  ~100 000 pedidos de 2016-2018, y la API histórica de Open-Meteo.
- **Etiqueta**: `review_score >= 4` → positiva, `<= 2` → negativa (la puntuación 3 se excluye).

## Flujo completo

```mermaid
flowchart LR
    subgraph ING["1. Ingesta - src/ingesta"]
        CSV[("CSV de Olist<br/>data/raw/")]
        GEO["centroides_por_estado<br/>mediana de clientes"]
        API{{"Open-Meteo<br/>archive-api"}}
        CLI["cliente_api.py<br/>httpx + gather + tenacity"]
        PYD["esquemas.py<br/>Pydantic v2"]
        CSV --> GEO --> CLI
        CLI <--> API
        CLI --> PYD
    end

    subgraph ETL["2. ETL - src/procesamiento"]
        LIMP["etl_pipeline.py<br/>limpieza, merge, lluvia 7d,<br/>interpolate, Pydantic"]
        AN["analisis.py<br/>groupby + PCA con np.linalg.svd"]
        LIMP --> AN
    end

    subgraph DL["3. Modelo - src/modelos"]
        ARQ["arquitectura.py<br/>Embedding, media, Dense"]
        ENT["entrenamiento.py<br/>70/15/15, vocabulario, fit"]
        EXP["exportacion.py<br/>JSON de pesos"]
        ARQ --> ENT --> EXP
    end

    subgraph WEB["4. Web - web/"]
        JS["app.js + TF.js<br/>tf.sequential + setWeights<br/>tf.tidy / dispose"]
    end

    CSV --> LIMP
    PYD -- "meteo_estados.parquet" --> LIMP
    LIMP --> RES[("resenas_modelo<br/>.parquet")] --> ENT
    ENT -- ".keras, SavedModel,<br/>metricas, curvas" --> SAL[("modelos_guardados/<br/>docs/")]
    EXP -- "modelo.json" --> JS
    USR(("Usuario")) -- "escribe una reseña" --> JS
```

### Ingesta asíncrona (una petición por estado)

```mermaid
sequenceDiagram
    autonumber
    participant M as ejecutar()
    participant G as descargar_meteo<br/>asyncio.gather
    participant S as Semaphore(5)
    participant T as pedir_meteo<br/>@retry tenacity
    participant A as Open-Meteo

    M->>G: 27 PeticionMeteo validadas con Pydantic
    par 27 corrutinas lanzadas a la vez
        G->>S: pedir_con_limite(peticion)
        S-->>G: entra (como mucho 5 dentro)
        G->>T: pedir_meteo(cliente, peticion)
        loop hasta 5 intentos con espera exponencial (1 s ... 30 s)
            T->>A: GET /v1/archive (timeout 10 s)
            alt 200 OK
                A-->>T: JSON diario
                T->>T: parsear_respuesta -> DiaMeteo (yield)
            else 429, 5xx o timeout
                A-->>T: error reintentable
                T->>T: espera y reintenta
            else otro 4xx
                A-->>T: ErrorApi, no se reintenta
            end
        end
        T-->>S: lista de dias o excepcion
        S-->>G: libera el hueco
    end
    G-->>M: resultados + fallos en un defaultdict
    Note over G,M: return_exceptions=True: un estado que falla no para al resto
    M->>M: resultados_a_dataframe -> meteo_estados.parquet
```

## Estructura

```
├── src/
│   ├── ingesta/        cliente_api.py (httpx async), esquemas.py (Pydantic)
│   ├── procesamiento/  etl_pipeline.py (ETL), analisis.py (groupby + PCA), texto.py (tokenizador)
│   └── modelos/        arquitectura.py, entrenamiento.py, exportacion.py
├── web/                index.html, app.js, styles.css, vendor/tf.min.js, modelo/modelo.json
├── tests/              pytest (un fichero por módulo de src)
├── scripts/            diagnostico_hardware.py, modelo_prueba.py
├── data/               sample_data.parquet (muestra; el resto lo ignora git)
└── docs/               curvas_loss.png, metricas.json
```

## Instalación

Requiere Miniconda o Anaconda. Probado en Windows 11 (CPU).

```bash
conda env create -f environment.yml   # crea ia_proyecto_final (Python 3.11, solo conda-forge)
conda activate ia_proyecto_final
```

`tensorflowjs` **no** está en `requirements.txt`: en Windows nativo no se puede
importar (depende de `tensorflow_decision_forests`) y en Colab es incompatible con
TF 2.22. El modelo se exporta a la web a mano con `src/modelos/exportacion.py`
(arquitectura, pesos y vocabulario en JSON) y se reconstruye en `web/app.js`.

> En Windows nativo TensorFlow >= 2.11 no usa GPU: el entrenamiento va en CPU
> (unos 12 s con este modelo).

## Variables de entorno

**No hace falta ninguna.** Open-Meteo no necesita clave de API y todas las rutas tienen
valores por defecto (se pueden cambiar con argumentos `--...` en cada script).

Opcional: `TF_CPP_MIN_LOG_LEVEL=3` silencia los mensajes informativos de TensorFlow.

## Pipeline completo (en orden, desde la raíz del repo)

```bash
# 0. Diagnóstico del hardware: CUDA / MPS / CPU y versiones -> diagnostico.json
python scripts/diagnostico_hardware.py

# 1. Datos: descarga el dataset de Olist de Kaggle y descomprime los 9 CSV en data/raw/

# 2. Ingesta: meteo diaria de los 27 estados -> data/interim/meteo_estados.parquet
python -m src.ingesta.cliente_api

# 3. ETL + análisis -> data/processed/*.parquet y data/sample_data.parquet
python -m src.procesamiento.etl_pipeline

# 4. Entrenamiento + evaluación + exportación
#    -> modelos_guardados/ (.keras, SavedModel, vocab.json, metricas.json)
#    -> docs/curvas_loss.png y web/modelo/modelo.json
python -m src.modelos.entrenamiento

# 5. Web
cd web
python -m http.server 8000      # y abrir http://localhost:8000
cd ..

# 6. Calidad
pytest                          # incluye --cov (mínimo 85 %)
mypy src tests scripts
```

Sin descargar nada se puede entrenar con la muestra incluida (500 reseñas):

```bash
python -m src.modelos.entrenamiento --datos data/sample_data.parquet --salida modelos_guardados/muestra --web modelos_guardados/muestra/modelo.json --curvas modelos_guardados/muestra/curvas.png
```

## Web (inferencia en el navegador)

```bash
cd web
python -m http.server 8000
```

Abre http://localhost:8000 en el navegador.

> **No funciona abriendo `index.html` con doble clic** (`file://`): el navegador
> bloquea el `fetch` de `modelo/modelo.json`. Hace falta servirla con un servidor
> local como el de arriba.

- Predicción en tiempo real mientras escribes (con *debounce* de 250 ms) y las palabras
  que reconoce el vocabulario marcadas en verde.
- Si ninguna palabra es conocida no predice; si más de la mitad son desconocidas avisa
  de baja fiabilidad.
- TensorFlow.js 4.22.0 está copiado en `web/vendor/tf.min.js`, así que la web funciona
  **sin internet**. Si esa copia faltara, se carga del CDN de jsDelivr.
- El *Panel técnico* (plegado) muestra backend, latencia, `tf.memory().numTensors`,
  un botón para estresar la memoria (200 predicciones sin fugas) y la verificación
  Python vs navegador (diferencia máxima 1,2e-7 sobre las
  5 531 reseñas de test, con los mismos ids en todas).

## Resultados

### ETL y análisis (98 167 reseñas)

| Clase de retraso | Puntuación media | % negativas | Pedidos |
|---|---:|---:|---:|
| a tiempo | 4,29 | 9,2 % | 89 023 |
| 1-3 días | 3,30 | 32,0 % | 1 841 |
| 4-7 días | 2,11 | 67,6 % | 1 740 |
| 8-14 días | 1,67 | 80,2 % | 1 439 |
| > 14 días | 1,72 | 78,4 % | 1 327 |

- El **retraso** es lo que más hunde la puntuación.
- Con más **lluvia** en los 7 días previos a la entrega sube el % de pedidos con
  retraso (3,5 % → 8,8 % del primer al último cuartil), pero la correlación de
  Spearman lluvia-retraso es solo 0,026: el efecto es pequeño y puede deberse al estado.
- **PCA** (6 variables numéricas, `np.linalg.svd`): PC1 29 % y PC2 27 % de la varianza.

### Modelo (test: 5 531 reseñas no vistas)

| Clase | Precisión | Recall | F1 |
|---|---:|---:|---:|
| Negativa | 0,811 | 0,945 | 0,873 |
| Positiva | 0,976 | 0,910 | 0,942 |

**Accuracy 0,920 · F1 macro 0,908.** Matriz de confusión (filas = real,
columnas = predicho): `[[1519, 88], [353, 3571]]`. El umbral óptimo en validación es
0,34 (F1 macro en test 0,917); se informa, pero la web usa 0,5.

![Curvas de loss y accuracy](docs/curvas_loss.png)

La `val_loss` es mínima en la **época 2** y luego sube mientras la de train sigue
bajando: inicio de sobreajuste. `EarlyStopping` restaura los pesos de esa época.
Detalle completo en [`docs/metricas.json`](docs/metricas.json).

### Mejora: marcar las negaciones

El tokenizador sustituye la primera palabra con contenido tras un negador (não, nada,
nem, nenhum, nunca, sem...) por `não_<palabra>`: "nenhum problema" → `nenhum`,
`não_problema`. Si ese token no está en el vocabulario se usa la palabra original.
Las listas viajan en `modelo.json` para que Python y la web usen las mismas.

Comparación con la misma división de datos y 5 semillas de entrenamiento
(media ± desviación típica del F1 macro):

| | Validación | Test |
|---|---:|---:|
| Antes | 0,9123 ± 0,0014 | 0,9045 ± 0,0009 |
| Después | 0,9135 ± 0,0011 | 0,9081 ± 0,0022 |

La mejora es pequeña, pero aparece con las 5 semillas tanto en validación como en test.

## Limitaciones

Tres reseñas **positivas** que el modelo original daba como negativas
(modelo publicado, semilla 42):

| Reseña | P(positiva) antes | P(positiva) ahora |
|---|---:|---:|
| "Não é ruim" | < 0,1 % | 0,2 % (sigue mal) |
| "Nada de ruim, recomendo" | 3,6 % | 11,6 % (sigue mal) |
| "Não tive nenhum problema" | 36,8 % | **83,4 %** (corregida) |

**Por qué fallaban**: el modelo es una **bolsa de palabras** (media de los embeddings),
así que ignora el orden y no capta las negaciones. "não", "ruim" y "problema"
aprendieron peso negativo.

**Por qué siguen fallando dos**: `não_ruim` solo aparece 2 veces en train y queda fuera
de las 5 000 palabras del vocabulario, así que se usa "ruim". `não_problema` sí tiene
ejemplos suficientes. Marcar negaciones solo ayuda con las combinaciones frecuentes.

**Mejoras posibles**: más datos con negaciones o una capa que vea el orden, como
Conv1D o LSTM.

Otras limitaciones: solo entiende portugués, ve como máximo las 40 primeras palabras,
el vocabulario es de 5 000 palabras y, como no mira la puntuación, la negación puede
saltar de una frase a la siguiente.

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
