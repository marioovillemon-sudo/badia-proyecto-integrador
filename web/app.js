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
 * Convierte un texto en ids de longitud fija (igual que en Python).
 * @param {string} texto
 * @param {Object<string, number>} vocabulario
 * @param {number} longitud
 * @returns {number[]} ids, forma (L,)
 */
function tokenizar(texto, vocabulario, longitud) {
  const palabras = texto.toLowerCase().match(PATRON_PALABRA) || [];
  const ids = palabras.map((p) => (p in vocabulario ? vocabulario[p] : ID_OOV));
  const recortados = ids.slice(0, longitud);
  while (recortados.length < longitud) recortados.push(ID_PAD);
  return recortados;
}

/**
 * Reconstruye la misma arquitectura que en Keras.
 * @param {{vocab_size:number, embedding_dim:number, longitud:number, mask_zero:boolean}} arq
 * @returns {tf.Sequential} entrada (N, L), salida (N, 1)
 */
function construirModelo(arq) {
  const red = tf.sequential();
  red.add(tf.layers.embedding({
    inputDim: arq.vocab_size,
    outputDim: arq.embedding_dim,
    inputShape: [arq.longitud],
    maskZero: arq.mask_zero,
  }));
  red.add(tf.layers.globalAveragePooling1d());
  red.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));
  return red;
}

/**
 * Carga los pesos del JSON comprobando las formas.
 * Los tensores temporales se liberan porque setWeights copia los valores.
 */
function cargarPesos(red, pesos) {
  const esperados = red.getWeights();
  if (esperados.length !== pesos.length) {
    throw new Error(`Numero de pesos distinto: ${esperados.length} vs ${pesos.length}`);
  }
  const tensores = pesos.map((p, i) => {
    const forma = esperados[i].shape.join(",");
    if (forma !== p.shape.join(",")) {
      throw new Error(`Forma distinta en ${p.nombre}: [${forma}] vs [${p.shape}]`);
    }
    return tf.tensor(p.valores, p.shape, "float32");
  });
  red.setWeights(tensores);
  tensores.forEach((t) => t.dispose());
}

/**
 * Predice la probabilidad de reseña positiva.
 * @param {string} texto
 * @returns {number} probabilidad entre 0 y 1
 */
function predecir(texto) {
  const arq = datos.arquitectura;
  const ids = tokenizar(texto, datos.vocabulario, arq.longitud);
  // tf.tidy libera todos los tensores intermedios
  return tf.tidy(() => {
    const x = tf.tensor2d([ids], [1, arq.longitud], "int32");
    return modelo.predict(x).dataSync()[0];
  });
}

// compara la prediccion del navegador con la de Python
function comprobarReferencia() {
  const filas = datos.prueba.map((p) => {
    const idsJs = tokenizar(p.texto, datos.vocabulario, datos.arquitectura.longitud);
    const mismosIds = idsJs.join(",") === p.ids.join(",");
    const predJs = predecir(p.texto);
    // python = null significa NaN en Keras (texto vacio con mascara)
    const diferencia = p.prediccion_python === null ? NaN : Math.abs(predJs - p.prediccion_python);
    return { texto: p.texto, mismosIds, python: p.prediccion_python, navegador: predJs, diferencia };
  });
  console.log("[comparacion]", JSON.stringify(filas));
  document.getElementById("comparacion").innerHTML = filas.map((f) =>
    `<tr><td>${f.texto || "(vacio)"}</td><td>${f.mismosIds ? "si" : "NO"}</td>` +
    `<td>${f.python === null ? "NaN" : f.python.toFixed(8)}</td><td>${f.navegador.toFixed(8)}</td>` +
    `<td class="${f.diferencia < 1e-6 ? "ok" : "mal"}">${Number.isNaN(f.diferencia) ? "n/a" : f.diferencia.toExponential(2)}</td></tr>`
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
  const prob = predecir(texto);
  document.getElementById("resultado").textContent =
    `${prob >= 0.5 ? "Positiva" : "Negativa"} (${(prob * 100).toFixed(1)} %)`;
}

async function iniciar() {
  const estado = document.getElementById("estado");
  try {
    const respuesta = await fetch(RUTA_MODELO);
    if (!respuesta.ok) throw new Error(`No se pudo leer ${RUTA_MODELO}`);
    datos = await respuesta.json();
    modelo = construirModelo(datos.arquitectura);
    cargarPesos(modelo, datos.pesos);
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
