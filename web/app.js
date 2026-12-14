// Inferencia en el navegador con TF.js: se reconstruye la red de Keras
// con tf.sequential y se cargan los pesos exportados por scripts/exportar_web.py

// ruta del modelo: ?modelo=... en la URL o el de por defecto
const params = new URLSearchParams(window.location.search);
const RUTA_MODELO = params.get("modelo") || "modelo/modelo.json";

// mismo tokenizador que src/procesamiento/texto.py
const PATRON_PALABRA = /[a-záàéíóúâêôãõçü]+/g;
const ID_PAD = 0;
const ID_OOV = 1;
const PREDICCIONES_TEST_MEMORIA = 100;

let modelo = null;
let datos = null;

/**
 * Convierte un texto en ids reales (sin relleno), recortados a `longitud`.
 * @param {string} texto
 * @param {Object<string, number>} vocabulario
 * @param {number} longitud
 * @returns {number[]} ids, forma (T,) con T <= longitud
 */
function idsReales(texto, vocabulario, longitud) {
  const palabras = texto.toLowerCase().match(PATRON_PALABRA) || [];
  const ids = palabras.map((p) => (p in vocabulario ? vocabulario[p] : ID_OOV));
  return ids.slice(0, longitud);
}

/**
 * Igual que tokenizar() de Python: ids reales + relleno con ID_PAD hasta `longitud`.
 * @returns {number[]} ids, forma (L,)
 */
function tokenizar(texto, vocabulario, longitud) {
  const ids = idsReales(texto, vocabulario, longitud);
  while (ids.length < longitud) ids.push(ID_PAD);
  return ids;
}

// orden en que cada capa de TF.js espera sus pesos (setWeights)
const ORDEN_PESOS = {
  embedding: ["embeddings"],
  dense: ["kernel", "bias"],
  batchnorm: ["gamma", "beta", "moving_mean", "moving_variance"],
};

/**
 * Crea la capa de TF.js equivalente a una capa exportada de Keras.
 * El embedding no tiene longitud fija (inputShape [null]): con mask_zero se
 * pasan solo los ids reales, y asi globalAveragePooling1d (que en TF.js
 * ignora la mascara) promedia solo tokens reales = media enmascarada de Keras.
 */
function crearCapa(capa) {
  switch (capa.tipo) {
    case "embedding":
      return tf.layers.embedding({ inputDim: capa.entrada, outputDim: capa.salida, inputShape: [null] });
    case "media_global":
      return tf.layers.globalAveragePooling1d();
    case "dense":
      return tf.layers.dense({ units: capa.unidades, activation: capa.activacion });
    case "batchnorm":
      return tf.layers.batchNormalization({ epsilon: capa.epsilon });
    case "activacion":
      return tf.layers.activation({ activation: capa.funcion });
    case "dropout":
      return tf.layers.dropout({ rate: capa.tasa }); // no hace nada al predecir
    default:
      throw new Error(`Capa no soportada: ${capa.tipo}`);
  }
}

/**
 * Reconstruye la misma red que en Keras, capa a capa y en el mismo orden.
 * @param {{capas: Object[]}} arq
 * @returns {tf.Sequential} entrada (N, T), salida (N, 1)
 */
function construirModelo(arq) {
  const red = tf.sequential();
  arq.capas.forEach((capa) => red.add(crearCapa(capa)));
  return red;
}

/**
 * Carga los pesos capa a capa y por nombre, comprobando las formas.
 * Los tensores temporales se liberan porque setWeights copia los valores.
 */
function cargarPesos(red, capas) {
  capas.forEach((capa, i) => {
    if (!capa.pesos) return;
    const capaTf = red.layers[i];
    const esperados = capaTf.getWeights();
    const tensores = ORDEN_PESOS[capa.tipo].map((nombre, j) => {
      const peso = capa.pesos[nombre];
      if (!peso) throw new Error(`Falta el peso ${nombre} en la capa ${i} (${capa.tipo})`);
      if (esperados[j].shape.join(",") !== peso.shape.join(",")) {
        throw new Error(`Forma distinta en ${capa.tipo}.${nombre}: [${esperados[j].shape}] vs [${peso.shape}]`);
      }
      return tf.tensor(peso.valores, peso.shape, "float32");
    });
    capaTf.setWeights(tensores);
    tensores.forEach((t) => t.dispose());
  });
}

/**
 * Predice la probabilidad de reseña positiva.
 * @param {string} texto
 * @returns {number|null} probabilidad entre 0 y 1, o null si no hay tokens
 */
function predecir(texto) {
  const arq = datos.arquitectura;
  // con mascara se pasan solo los ids reales; sin mascara, con relleno como en Keras
  const ids = arq.mask_zero
    ? idsReales(texto, datos.vocabulario, arq.longitud)
    : tokenizar(texto, datos.vocabulario, arq.longitud);
  if (ids.length === 0) return null; // 0 tokens: Keras daria NaN (0/0)
  // tf.tidy libera todos los tensores intermedios
  return tf.tidy(() => {
    const x = tf.tensor2d([ids], [1, ids.length], "int32");
    return modelo.predict(x).dataSync()[0];
  });
}

const formatear = (v) => (v === null ? "sin prediccion" : v.toFixed(8));

// compara la prediccion del navegador con la de Python
function comprobarReferencia() {
  const filas = datos.prueba.map((p) => {
    const idsJs = tokenizar(p.texto, datos.vocabulario, datos.arquitectura.longitud);
    const mismosIds = idsJs.join(",") === p.ids.join(",");
    const predJs = predecir(p.texto);
    // python = null significa NaN en Keras (texto vacio con mascara)
    let diferencia;
    if (p.prediccion_python === null || predJs === null) {
      diferencia = p.prediccion_python === predJs ? 0 : Infinity; // ambos null = coinciden
    } else {
      diferencia = Math.abs(predJs - p.prediccion_python);
    }
    return { texto: p.texto, mismosIds, python: p.prediccion_python, navegador: predJs, diferencia };
  });
  console.log("[comparacion]", JSON.stringify(filas));
  document.getElementById("comparacion").innerHTML = filas.map((f) =>
    `<tr><td>${f.texto || "(vacio)"}</td><td>${f.mismosIds ? "si" : "NO"}</td>` +
    `<td>${formatear(f.python)}</td><td>${formatear(f.navegador)}</td>` +
    `<td class="${f.diferencia < 1e-6 ? "ok" : "mal"}">${f.diferencia.toExponential(2)}</td></tr>`
  ).join("");
}

// muestra que no hay fugas: el numero de tensores no crece
function comprobarMemoria() {
  const antes = tf.memory().numTensors;
  for (let i = 0; i < PREDICCIONES_TEST_MEMORIA; i++) predecir("produto muito bom");
  const despues = tf.memory().numTensors;
  const texto = `Tensores antes: ${antes} / despues de ${PREDICCIONES_TEST_MEMORIA} predicciones: ${despues}`;
  console.log("[memoria]", texto);
  document.getElementById("memoria").textContent = texto;
}

function mostrarPrediccion() {
  const texto = document.getElementById("entrada").value;
  const resultado = document.getElementById("resultado");
  const cobertura = contarDesconocidas(texto);
  if (cobertura.total === 0) {
    resultado.textContent = "Escribe al menos una palabra para predecir.";
    return;
  }
  if (cobertura.desconocidas === cobertura.total) {
    resultado.textContent = "No reconozco ninguna palabra.";
    return;
  }
  const prob = predecir(texto);
  let mensaje = `${prob >= 0.5 ? "Positiva" : "Negativa"} (${(prob * 100).toFixed(1)} %)`;
  if (cobertura.desconocidas > cobertura.total / 2) {
    mensaje += ` - baja fiabilidad: no reconozco ${cobertura.desconocidas} de ${cobertura.total} palabras`;
  }
  resultado.textContent = mensaje;
}

/**
 * Cuenta las palabras del texto (ya recortadas a `longitud`) y cuantas son <oov>.
 * @param {string} texto
 * @returns {{total: number, desconocidas: number}}
 */
function contarDesconocidas(texto) {
  const ids = idsReales(texto, datos.vocabulario, datos.arquitectura.longitud);
  return { total: ids.length, desconocidas: ids.filter((id) => id === ID_OOV).length };
}

async function iniciar() {
  const estado = document.getElementById("estado");
  try {
    const respuesta = await fetch(RUTA_MODELO);
    if (!respuesta.ok) throw new Error(`No se pudo leer ${RUTA_MODELO}`);
    datos = await respuesta.json();
    modelo = construirModelo(datos.arquitectura);
    cargarPesos(modelo, datos.arquitectura.capas);
    estado.textContent = `Modelo cargado: ${RUTA_MODELO} (mask_zero=${datos.arquitectura.mask_zero})`;
    comprobarReferencia();
    comprobarMemoria();
    document.getElementById("entrada").addEventListener("input", mostrarPrediccion);
  } catch (error) {
    console.error("[error]", error.message);
    estado.textContent = `Error: ${error.message}`;
  }
}

// liberar el modelo al cerrar la pagina
window.addEventListener("beforeunload", () => { if (modelo) modelo.dispose(); });
iniciar();
