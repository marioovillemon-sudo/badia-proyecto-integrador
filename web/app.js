// Inferencia en el navegador con TF.js.
// La red de Keras se reconstruye capa a capa con tf.sequential y se cargan
// los pesos exportados por src/modelos/exportacion.py (web/modelo/modelo.json).

// ===================== configuracion =====================

// ruta del modelo: ?modelo=... en la URL o el de por defecto
const RUTA_MODELO = new URLSearchParams(window.location.search).get("modelo") || "modelo/modelo.json";

// mismo tokenizador que src/procesamiento/texto.py
const PATRON_PALABRA = /[a-záàéíóúâêôãõçü]+/g;
const ID_PAD = 0;
const ID_OOV = 1;

const UMBRAL = 0.5;
const PROB_MIN_VISIBLE = 0.001; // por debajo se muestra "< 0,1 %"
const PROB_MAX_VISIBLE = 0.999; // por encima se muestra "> 99,9 %"
const ESPERA_DEBOUNCE_MS = 250;
const PREDICCIONES_ESTRES = 200;
const MUESTRAS_LATENCIA = 20;
const TOLERANCIA = 1e-6;

// orden en que cada capa de TF.js espera sus pesos (setWeights)
const ORDEN_PESOS = {
  embedding: ["embeddings"],
  dense: ["kernel", "bias"],
  batchnorm: ["gamma", "beta", "moving_mean", "moving_variance"],
};

// reseñas reales del conjunto de test de Olist (no vistas al entrenar)
const EJEMPLOS = [
  { nombre: "Positiva 1", texto: "O produto veio como descrito na página e chegou bem antes do prazo determinado. Recomendo!" },
  { nombre: "Positiva 2", texto: "Recebi o produto antes do prazo. Recomendo a todos a comprar dessa loja." },
  { nombre: "Negativa 1", texto: "Bom dia, este produto já passou da data prevista de entrega, não recomendo está loja, aguardo retorno" },
  { nombre: "Negativa 2", texto: "Me foi entregue o modelo errado e não e original. Solicitei a devolução." },
  { nombre: "Inventada", texto: "Blorfo zintra mépulo" },
];

// ===================== estado =====================

let modelo = null; // tf.Sequential
let datos = null;  // JSON exportado: arquitectura, vocabulario, negacion, prueba
const latencias = [];

// ===================== utilidades =====================

const $ = (id) => document.getElementById(id);

// crea un elemento con texto (nunca innerHTML: evita inyectar HTML)
function crearElemento(etiqueta, texto, clase) {
  const elemento = document.createElement(etiqueta);
  elemento.textContent = texto;
  if (clase) elemento.className = clase;
  return elemento;
}

// ejecuta fn solo cuando han pasado `ms` sin nuevas llamadas
function debounce(fn, ms) {
  let temporizador = null;
  return (...argumentos) => {
    clearTimeout(temporizador);
    temporizador = setTimeout(() => fn(...argumentos), ms);
  };
}

// porcentaje con 1 decimal; en los extremos no muestra un engañoso "0 %" o "100 %"
function formatearPorcentaje(probabilidad) {
  if (probabilidad < PROB_MIN_VISIBLE) return "< 0,1 %";
  if (probabilidad > PROB_MAX_VISIBLE) return "> 99,9 %";
  return `${(probabilidad * 100).toLocaleString("es-ES", { maximumFractionDigits: 1 })} %`;
}

// ===================== tokenizador =====================

// igual que marcar_negaciones() de Python: "não é ruim" -> "não", "é", "não_ruim"
function marcarNegaciones(palabras) {
  const { prefijo, negadores, puente } = datos.negacion;
  let negando = false;
  return palabras.map((palabra) => {
    if (negadores.includes(palabra)) {
      negando = true;
      return palabra;
    }
    if (!negando || puente.includes(palabra)) return palabra;
    negando = false;
    return prefijo + palabra;
  });
}

// hasOwn y no `in`: "constructor" existe en todos los objetos de JS por herencia
function enVocabulario(palabra) {
  return Object.hasOwn(datos.vocabulario, palabra);
}

/**
 * Analiza cada palabra del texto: su id y si el modelo la reconoce.
 * Si la palabra negada no esta en el vocabulario se usa la original.
 * Las que pasan de `longitud` se marcan como recortadas (el modelo no las ve).
 * @param {string} texto
 * @returns {{palabra: string, id: number, estado: string}[]}
 */
function analizarTexto(texto) {
  const palabras = texto.toLowerCase().match(PATRON_PALABRA) || [];
  return marcarNegaciones(palabras).map((marcada, posicion) => {
    const palabra = enVocabulario(marcada) ? marcada : palabras[posicion];
    const id = enVocabulario(palabra) ? datos.vocabulario[palabra] : ID_OOV;
    let estado = id === ID_OOV ? "desconocida" : "conocida";
    if (posicion >= datos.arquitectura.longitud) estado = "recortada";
    return { palabra, id, estado };
  });
}

// ids reales (sin relleno) de las palabras que ve el modelo, forma (T,)
function idsReales(analisis) {
  return analisis.filter((p) => p.estado !== "recortada").map((p) => p.id);
}

// igual que tokenizar() de Python: ids reales + relleno hasta `longitud`, forma (L,)
function tokenizar(texto) {
  const ids = idsReales(analizarTexto(texto));
  while (ids.length < datos.arquitectura.longitud) ids.push(ID_PAD);
  return ids;
}

// ===================== construccion del modelo =====================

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

// reconstruye la red capa a capa: entrada (N, T) -> salida (N, 1)
function construirModelo(arquitectura) {
  const red = tf.sequential();
  arquitectura.capas.forEach((capa) => red.add(crearCapa(capa)));
  return red;
}

// crea los tensores de una capa en el orden de TF.js, comprobando formas
function tensoresDeCapa(capa, esperados, indice) {
  return ORDEN_PESOS[capa.tipo].map((nombre, j) => {
    const peso = capa.pesos[nombre];
    if (!peso) throw new Error(`Falta el peso ${nombre} en la capa ${indice} (${capa.tipo})`);
    if (esperados[j].shape.join(",") !== peso.shape.join(",")) {
      throw new Error(`Forma distinta en ${capa.tipo}.${nombre}: [${esperados[j].shape}] vs [${peso.shape}]`);
    }
    return tf.tensor(peso.valores, peso.shape, "float32");
  });
}

// carga los pesos capa a capa; setWeights copia, asi que se liberan los temporales
function cargarPesos(red, capas) {
  capas.forEach((capa, i) => {
    if (!capa.pesos) return;
    const capaTf = red.layers[i];
    const tensores = tensoresDeCapa(capa, capaTf.getWeights(), i);
    capaTf.setWeights(tensores);
    tensores.forEach((t) => t.dispose());
  });
}

// ===================== inferencia =====================

/**
 * Probabilidad de reseña positiva para una secuencia de ids.
 * tf.tidy libera todos los tensores intermedios; se devuelve un numero.
 * @param {number[]} ids forma (T,)
 * @returns {number}
 */
function inferir(ids) {
  return tf.tidy(() => {
    const x = tf.tensor2d([ids], [1, ids.length], "int32"); // (1, T)
    return modelo.predict(x).dataSync()[0];                 // (1, 1) -> numero
  });
}

/**
 * Salida en bruto del modelo (sin reglas de fiabilidad), como en Keras.
 * @returns {number|null} null si no hay palabras (Keras daria NaN = 0/0)
 */
function predecir(texto) {
  const ids = datos.arquitectura.mask_zero ? idsReales(analizarTexto(texto)) : tokenizar(texto);
  return ids.length === 0 ? null : inferir(ids);
}

// predice midiendo la latencia (media de las ultimas MUESTRAS_LATENCIA)
function predecirMidiendo(ids) {
  const inicio = performance.now();
  const probabilidad = inferir(ids);
  latencias.push(performance.now() - inicio);
  if (latencias.length > MUESTRAS_LATENCIA) latencias.shift();
  return probabilidad;
}

// ===================== interfaz: entrada y resultado =====================

function pintarContador(analisis) {
  const desconocidas = analisis.filter((p) => p.estado === "desconocida").length;
  const n = analisis.length;
  $("contador").textContent =
    `${n} palabra${n === 1 ? "" : "s"} · ${desconocidas} desconocida${desconocidas === 1 ? "" : "s"}` +
    ` (el modelo ve las primeras ${datos.arquitectura.longitud})`;
}

function pintarPalabras(analisis) {
  const lista = $("palabras");
  lista.replaceChildren(
    ...analisis.map((p) => crearElemento("li", p.palabra, `palabra palabra--${p.estado}`))
  );
}

// muestra un mensaje sin prediccion (barra vacia)
function mostrarMensaje(texto) {
  $("resultado").className = "resultado";
  $("resultado-texto").textContent = texto;
  $("barra-relleno").style.width = "0";
  $("resultado-aviso").hidden = true;
}

function mostrarPrediccion(probabilidad, aviso) {
  const positiva = probabilidad >= UMBRAL;
  $("resultado").className = `resultado resultado--${positiva ? "positiva" : "negativa"}`;
  $("resultado-texto").textContent =
    `${positiva ? "Positiva" : "Negativa"} · P(positiva) = ${formatearPorcentaje(probabilidad)}`;
  $("barra-relleno").style.width = `${probabilidad * 100}%`;
  $("resultado-aviso").hidden = !aviso;
  $("resultado-aviso").textContent = aviso || "";
}

// decide que mostrar segun cuantas palabras reconoce el modelo
function actualizarResultado(analisis) {
  const vistas = analisis.filter((p) => p.estado !== "recortada");
  const desconocidas = vistas.filter((p) => p.estado === "desconocida").length;
  if (vistas.length === 0) return mostrarMensaje("Escribe al menos una palabra para predecir.");
  if (desconocidas === vistas.length) return mostrarMensaje("No reconozco ninguna palabra.");
  const probabilidad = predecirMidiendo(idsReales(analisis));
  const aviso = desconocidas > vistas.length / 2
    ? `Baja fiabilidad: no reconozco ${desconocidas} de ${vistas.length} palabras.`
    : "";
  mostrarPrediccion(probabilidad, aviso);
  actualizarPanel();
}

const actualizarResultadoConEspera = debounce(actualizarResultado, ESPERA_DEBOUNCE_MS);

// al escribir: palabras al momento, prediccion con debounce
function alEscribir() {
  const analisis = analizarTexto($("entrada").value);
  pintarContador(analisis);
  pintarPalabras(analisis);
  actualizarResultadoConEspera(analisis);
}

// al pulsar un ejemplo: sin esperar
function usarEjemplo(texto) {
  $("entrada").value = texto;
  const analisis = analizarTexto(texto);
  pintarContador(analisis);
  pintarPalabras(analisis);
  actualizarResultado(analisis);
}

function crearBotonesEjemplo() {
  $("ejemplos").replaceChildren(...EJEMPLOS.map((ejemplo) => {
    const boton = crearElemento("button", ejemplo.nombre);
    boton.type = "button";
    boton.title = ejemplo.texto;
    boton.addEventListener("click", () => usarEjemplo(ejemplo.texto));
    return boton;
  }));
}

// ===================== panel tecnico =====================

function actualizarPanel() {
  const memoria = tf.memory();
  $("num-tensores").textContent = String(memoria.numTensors);
  $("num-bytes").textContent = `${(memoria.numBytes / 1024).toLocaleString("es-ES", { maximumFractionDigits: 1 })} KB`;
  if (latencias.length) {
    const media = latencias.reduce((a, b) => a + b, 0) / latencias.length;
    $("latencia").textContent = `${media.toFixed(2)} ms (ultimas ${latencias.length})`;
  }
}

function pintarInfoModelo() {
  $("backend").textContent = tf.getBackend();
  $("parametros").textContent = modelo.countParams().toLocaleString("es-ES");
  const tamVocab = Object.keys(datos.vocabulario).length.toLocaleString("es-ES");
  $("vocabulario").textContent = `${tamVocab} palabras · L = ${datos.arquitectura.longitud}`;
}

// muchas predicciones seguidas: el numero de tensores no debe crecer
function estresar() {
  const antes = tf.memory().numTensors;
  const ids = idsReales(analizarTexto(EJEMPLOS[0].texto));
  for (let i = 0; i < PREDICCIONES_ESTRES; i++) predecirMidiendo(ids);
  const despues = tf.memory().numTensors;
  const veredicto = antes === despues ? "sin fugas" : "¡FUGA DE MEMORIA!";
  $("resultado-estres").textContent =
    `${PREDICCIONES_ESTRES} predicciones: tensores ${antes} → ${despues} (${veredicto})`;
  console.log("[memoria]", antes, despues);
  actualizarPanel();
}

// fila de la tabla de verificacion Python vs navegador
function filaComparacion(prueba) {
  const mismosIds = tokenizar(prueba.texto).join(",") === prueba.ids.join(",");
  const navegador = predecir(prueba.texto);
  const python = prueba.prediccion_python; // null = NaN en Keras
  const diferencia = python === null || navegador === null
    ? (python === navegador ? 0 : Infinity)
    : Math.abs(navegador - python);
  return { texto: prueba.texto, mismosIds, python, navegador, diferencia };
}

function pintarVerificacion() {
  const filas = datos.prueba.map(filaComparacion);
  console.log("[comparacion]", JSON.stringify(filas));
  const formatear = (v) => (v === null ? "sin predicción" : v.toFixed(8));
  $("comparacion").replaceChildren(...filas.map((f) => {
    const tr = document.createElement("tr");
    tr.append(
      crearElemento("td", f.texto || "(vacío)"),
      crearElemento("td", f.mismosIds ? "sí" : "NO", f.mismosIds ? "ok" : "mal"),
      crearElemento("td", formatear(f.python)),
      crearElemento("td", formatear(f.navegador)),
      crearElemento("td", f.diferencia.toExponential(2), f.diferencia < TOLERANCIA ? "ok" : "mal"),
    );
    return tr;
  }));
}

// ===================== arranque y cierre =====================

function ponerEstado(texto, tipo) {
  $("estado").textContent = texto;
  $("estado").className = `estado estado--${tipo}`;
}

async function cargarDatos() {
  const respuesta = await fetch(RUTA_MODELO);
  if (!respuesta.ok) throw new Error(`No se pudo leer ${RUTA_MODELO} (HTTP ${respuesta.status})`);
  return respuesta.json();
}

function activarInterfaz() {
  $("entrada").disabled = false;
  $("boton-estres").disabled = false;
  $("entrada").addEventListener("input", alEscribir);
  $("boton-estres").addEventListener("click", estresar);
  crearBotonesEjemplo();
  $("entrada").focus();
}

async function iniciar() {
  try {
    if (typeof tf === "undefined") throw new Error("No se pudo cargar TensorFlow.js");
    await tf.ready();
    datos = await cargarDatos();
    modelo = construirModelo(datos.arquitectura);
    cargarPesos(modelo, datos.arquitectura.capas);
    inferir([ID_OOV]); // calentamiento: la primera prediccion compila los shaders
    pintarInfoModelo();
    pintarVerificacion();
    actualizarPanel();
    activarInterfaz();
    ponerEstado("Modelo listo", "listo");
  } catch (error) {
    console.error("[error]", error);
    ponerEstado(`Error: ${error.message}`, "error");
  }
}

// liberar el modelo (y sus pesos en GPU) al cerrar la pagina
window.addEventListener("pagehide", () => {
  if (modelo) modelo.dispose();
});

iniciar();
