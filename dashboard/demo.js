"use strict";

const el = id => document.getElementById(id);
const names = {baseline: "Referencia tabular", autoencoder: "Autoencoder", gnn: "GraphSAGE", hybrid: "Híbrido GNN–AE"};
const datasets = {ieee: "IEEE-CIS", paysim: "PaySim"};
const titles = ["Carga y preparación", "Grafo temporal", "Los cuatro modelos", "Desempeño en prueba", "Costo computacional", "Explicación con SHAP"];
const shortNames = ["Preparar los datos", "Construir el grafo", "Entrenar los modelos", "Comparar métricas", "Medir tiempos", "Explicar con SHAP"];
const required = ["data", "graph", "graph", "rows", "rows", "shap"];
const scripts = [
  "Cargo un tramo de las transacciones originales. Lo divido cronológicamente en entrenamiento, validación y prueba. Aprendo reglas de transformación como la imputación y la codificación solo con entrenamiento y después las aplico a los otros períodos.",
  "Cada nodo es una transacción. Las líneas representan relaciones históricas del caso que vamos a seguir. Busco operaciones anteriores dentro de 72 horas y hasta tres por clave antes de formar cada conexión.",
  "La referencia aprende de la tabla. El autoencoder reconstruye la operación y su error es una señal de anomalía. GraphSAGE calcula un resumen de vecinos anteriores y también usa una rama tabular. El híbrido reúne el latente, la señal relacional, la proyección tabular y el error para obtener un puntaje.",
  "Los cuatro modelos se evalúan sobre las mismas operaciones de prueba. AP resume precisión y recuperación a distintos umbrales. Para precisión, recuperación y F1 utilizo el umbral seleccionado en validación. El umbral operativo de falsas alertas se selecciona por separado.",
  "Mido entrenamiento, validación e inferencia por separado. El entrenamiento del híbrido incluye el preentrenamiento de su autoencoder. La inferencia corresponde a todo el conjunto de prueba de esta demostración.",
  "Sigo la misma transacción del grafo. Mantengo fijos el grafo y los atributos de los vecinos y calculo cuánto subió o bajó su puntaje por cada grupo de atributos. El ranking resume la magnitud media en cuatro casos de prueba seleccionados al azar."
];
const formatted = new Intl.NumberFormat("es-PE");
const decimals = new Intl.NumberFormat("es-PE", {minimumFractionDigits: 2, maximumFractionDigits: 2});
const num = (v, places = 3) => v == null ? "Sin alertas" : Number(v).toFixed(places);
const pct = v => decimals.format(v * 100) + " %";
const integer = v => formatted.format(v);
const compact = v => decimals.format(v);
const safe = v => String(v).replace(/[&<>"']/g, x => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[x]);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const ink = "#e2edf4", dim = "#a9c5d3", aqua = "#5cdfc7", yellow = "#f5b86c", blue = "#7bb8ff", orange = "#ffa195";
let state = {status: "idle"}, step = 0, model = "autoencoder", pending = false, fetching = false;
let lastContent = "";
let playback = null;

const table = (labels, rows, best = -1) =>
  '<div class="scroll"><table><thead><tr>' + labels.map(x => '<th scope="col">' + safe(x) + '</th>').join("") +
  '</tr></thead><tbody>' + rows.map((row, i) => '<tr' + (i === best ? ' class="best"' : "") + '><th scope="row">' +
  safe(row[0]) + '</th>' + row.slice(1).map(x => '<td>' + safe(x) + '</td>').join("") + '</tr>').join("") +
  '</tbody></table></div>';
const stat = (title, value) => '<div class="stat"><span>' + safe(title) + '</span><b>' + safe(value) + '</b></div>';
const stats = (...items) => '<div class="stat-grid">' + items.join("") + '</div>';
const columns = (left, right) => '<div class="columns"><div class="block">' + left + '</div><div class="block">' + right + '</div></div>';
const caption = content => '<p class="caption">' + safe(content) + '</p>';
const intro = content => '<p class="intro">' + safe(content) + '</p>';
const canvas = (label, height = 290) => '<div class="visual"><canvas width="1000" height="' + height +
  '" aria-label="' + safe(label) + '" role="img"></canvas></div>';

function label(ctx, text, x, y, {color = ink, size = 20, align = "left", bold = false} = {}) {
  ctx.fillStyle = color;
  ctx.font = (bold ? "600 " : "") + size + 'px "Segoe UI", sans-serif';
  ctx.textAlign = align;
  ctx.fillText(text, x, y);
}

function box(ctx, x, y, w, h, color, radius = 5) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, radius);
  ctx.fillStyle = color;
  ctx.fill();
}

function line(ctx, x, y, x2, y2, color, width = 2) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function stopPlayback() {
  if (playback) cancelAnimationFrame(playback.frame);
  playback = null;
  el("playback").hidden = true;
  el("timeline").hidden = true;
}

function drawPlayback(scene) {
  const progress = scene.elapsed / scene.duration;
  scene.ctx.clearRect(0, 0, scene.width, scene.height);
  scene.paint(scene.ctx, progress);
  el("position").value = Math.round(progress * 1000);
  el("clock").value = (scene.elapsed / 1000).toFixed(1).replace(".", ",") + " s";
}

function setPlaying(playing, reset = false) {
  const scene = playback;
  if (!scene) return;
  cancelAnimationFrame(scene.frame);
  if (reset) scene.elapsed = 0;
  scene.running = playing;
  el("play").textContent = playing ? "Pausar" : "Reproducir";
  drawPlayback(scene);
  if (!playing) return;
  let previous;
  function tick(now) {
    if (playback !== scene || !scene.running) return;
    // Start at the first visible frame and avoid skipping ahead on tab switches.
    const delta = previous === undefined ? 0 : Math.min(now - previous, 64);
    previous = now;
    scene.elapsed = Math.min(scene.duration, scene.elapsed + delta);
    drawPlayback(scene);
    if (scene.elapsed < scene.duration) scene.frame = requestAnimationFrame(tick);
    else {
      scene.running = false;
      el("play").textContent = "Reproducir";
    }
  }
  scene.frame = requestAnimationFrame(tick);
}

function animate(duration, paint) {
  const item = el("stage-body").querySelector("canvas");
  if (!item) return;
  const width = item.width, height = item.height;
  const scale = Math.min(2, window.devicePixelRatio || 1);
  item.width = Math.round(width * scale);
  item.height = Math.round(height * scale);
  const ctx = item.getContext("2d");
  ctx.scale(scale, scale);
  playback = {ctx, width, height, duration, paint, elapsed: reduced.matches ? duration : 0};
  el("playback").hidden = false;
  el("timeline").hidden = false;
  setPlaying(!reduced.matches);
}

function dataStage() {
  const d = state.data;
  const dd = state.dataset === "ieee" ? "Día relativo" : "Paso";
  const parts = Object.entries(d.splits);
  const partNames = {train:"Entrenamiento", validation:"Validación", test:"Prueba"};
  const colors = [aqua, blue, yellow];
  const rate = Object.values(d.splits).reduce((s, part) => s + part.fraud, 0) / d.rows;
  el("stage-body").innerHTML = intro("El CSV contiene atributos y una etiqueta de fraude. Distribuimos las operaciones en tres períodos consecutivos.") +
    stats(stat("Transacciones", integer(d.rows)), stat("Fraude en la ventana", pct(rate)), stat("Atributos tras transformar", integer(d.features))) +
    canvas("Distribución temporal de las tres particiones", 155) +
    table(["Partición","Operaciones","Fraudes","Prevalencia"], parts.map(([key, p]) => [partNames[key], integer(p.rows), integer(p.fraud), pct(p.fraud_rate)])) +
    columns('<h3>Primeros registros de entrenamiento</h3>' + table([dd,"Importe","Etiqueta"], d.samples.map(r => [num(r.time, 3), compact(r.amount), r.fraud ? "Fraude" : "Legítima"])),
      '<h3>Faltantes en la ventana</h3>' + table(["Atributo","Faltantes"], d.missing.map(r => [r.name, pct(r.rate)])) +
      caption("La transformación se ajusta con entrenamiento. Validación y prueba reciben esa misma transformación.")) +
    '<h3>Distribución por período</h3>' + table([dd,"Operaciones","Fraudes"], d.periods.map(p => [p.period, integer(p.rows), integer(p.fraud)]));
  animate(3300, (ctx, p) => {
    demoMotion.field(ctx,155);
    let x = 42;
    parts.forEach(([key, part], i) => {
      const width = part.rows / d.rows * 916;
      const reveal = demoMotion.ease(p,i*.15,.59+i*.18);
      label(ctx, partNames[key], x + width / 2, 48, {align:"center", size:18});
      box(ctx, x + 2, 68, Math.max(0, (width - 4) * reveal), 26, colors[i], 4);
      label(ctx, integer(part.rows), x + width / 2, 120, {align:"center", color:dim, size:17});
      x += width;
    });
  });
}

function graphStage() {
  const g = state.graph;
  const rel = state.dataset === "ieee" ? "claves inferidas de tarjeta, tarjeta con correo y dispositivo" : "cuentas de origen y destino";
  el("stage-body").innerHTML = intro("Cada nodo es una transacción. El grafo utiliza " + rel + " para vincular operaciones anteriores.") +
    stats(stat("Aristas en el contexto de prueba", integer(g.totals.test.edges)), stat("Vecinos directos del caso", g.incoming), stat("Ventana histórica", g.hours + " h")) +
    canvas("Las transacciones anteriores envían información al nodo de prueba",340) +
    caption("Subgrafo real de un salto. El orden de aparición es cronológico. La posición horizontal facilita la lectura y la diferencia temporal se indica en horas. El caso se seleccionó por número de vecinos directos.") +
    table(["Nodo", "Distancia al objetivo", "Rol"], g.nodes.map(n => ["T" + n.id, num(n.seconds_ago / 3600, 2) + " h", n.id === g.target ? "Objetivo" : "Vecino anterior"]));
  animate(6200, (ctx, p) => demoMotion.graph(ctx,g,p));
}

function pipeline(ctx, progress, labels, details, color) {
  const n = labels.length, padding = 31, gap = 37;
  const width = (1000 - 2 * padding - gap * (n-1)) / n;
  const y = 100;
  labels.forEach((name, i) => {
    const x = padding + i*(width+gap);
    const reveal = Math.max(0, Math.min(1, progress * 2.15 - i/n));
    if (i) {
      const flow = Math.max(0, Math.min(1, (progress * 2.5 - (i-1)/n - .22) * 1.8));
      line(ctx, x-gap, y+39, x, y+39, "#446475");
      if (flow > 0) line(ctx, x-gap, y+39, x-gap+gap*flow, y+39, color, 3);
    }
    ctx.globalAlpha = .26 + reveal*.74;
    box(ctx, x, y, width, 91, "#24495e", 8);
    box(ctx, x, y, width * reveal, 4, color, 2);
    label(ctx, name, x+width/2, y+37, {size:19, align:"center", bold:true});
    label(ctx, details[i], x+width/2, y+64, {color:dim, align:"center", size:16});
  });
  ctx.globalAlpha = 1;
}

function modelStage() {
  const t = state.trace;
  if (!t) {
    el("stage-body").innerHTML = intro("Los modelos usan las mismas particiones. Al terminar la evaluación podrás seguir una transacción por las cuatro arquitecturas.") +
      table(["Modelo", "Entrenamiento y umbral de validación"], Object.entries(names).map(([key,name]) =>
        [name, state.trained?.includes(key) ? "Completado" : "Pendiente"]));
    return;
  }
  const tabs = '<div class="model-tabs" role="group" aria-label="Arquitectura">' + Object.entries(names).map(([key, name]) =>
    '<button type="button" data-model="' + key + '" aria-pressed="' + (key === model) + '">' + name + '</button>').join("") + '</div>';
  const info = {
    baseline: "La referencia tabular aprende sobre los atributos transformados mediante gradient boosting de histogramas.",
    autoencoder: "El encoder comprime los atributos en un vector de 16 valores. El decoder reconstruye la entrada y se calcula el error absoluto medio.",
    gnn: "GraphSAGE agrega por promedio los vecinos entrantes en dos capas. También incorpora una proyección de los atributos tabulares antes de clasificar.",
    hybrid: "El híbrido concatena el latente del autoencoder, el embedding de GraphSAGE, una proyección tabular y el error de reconstrucción."
  };
  el("stage-body").innerHTML = intro("Sigue a T" + state.graph.target + " dentro de cada modelo entrenado en esta corrida.") + tabs + intro(info[model]) +
    canvas("Flujo del modelo para la misma transacción", {autoencoder:440,gnn:440,hybrid:400,baseline:275}[model]) +
    caption({
      autoencoder: "La escena muestra una selección de neuronas, pesos aprendidos y activaciones del caso. La entrada del encoder ya incluye la ponderación de atributos.",
      gnn: "Se muestran enlaces reales seleccionados de hasta dos saltos. Los vectores se calcularon con todo el contexto del nodo. El puntaje también incorpora la rama tabular.",
      hybrid: "Los segmentos muestran valores reales de cada rama de esta inferencia. Las señales completas se concatenan para calcular el puntaje.",
      baseline: "El diagrama resume el recorrido de la referencia tabular para esta transacción."
    }[model]) +
    (model === "autoencoder" ? table(["Atributo transformado","Entrada","Reconstrucción","Error absoluto"], t.reconstruction.map(f =>
      [f.name, num(f.input), num(f.reconstructed), num(Math.abs(f.input-f.reconstructed))])) : "") +
    stats(stat(model === "autoencoder" ? "Error absoluto medio" : "Puntaje del modelo", num(t.scores[model], 4)),
      stat(model === "hybrid" ? "Componentes del vector fusionado" : "Atributos de entrada",
        model === "hybrid" ? t.fusion.reduce((a,b)=>a+b,0) : t.columns));
  el("stage-body").querySelectorAll("[data-model]").forEach(button => button.addEventListener("click", () => {
    model = button.dataset.model;
    show(true);
    el("stage-body").querySelector('[data-model="' + model + '"]').focus();
  }));
  if (model === "autoencoder") animate(9800, (ctx,p) => demoMotion.autoencoder(ctx,t,p));
  else if (model === "gnn") animate(8500, (ctx,p) => demoMotion.graph(ctx,state.graph,p,t));
  else if (model === "hybrid") animate(7600, (ctx,p) => demoMotion.hybrid(ctx,t,p));
  else animate(4600, (ctx,p) => {
    demoMotion.field(ctx,275);
    pipeline(ctx,demoMotion.ease(p),["Entrada","Gradient boosting","Puntaje"],
      [t.columns+" atributos","Árboles por histogramas",num(t.scores.baseline,4)],aqua);
  });
}

function metricStage() {
  const keys = ["auc_pr", "auc_roc", "precision", "recall", "f1"];
  const rows = state.rows;
  const best = rows.reduce((a,r,i) => r.metrics.auc_pr > rows[a].metrics.auc_pr ? i : a, 0);
  const colors = [blue, yellow, aqua, orange];
  const mappings = rows.map(r => [names[r.model], ...keys.map(k => pct(r.metrics[k])),
    compact(r.metrics.false_positives_per_1000), num(r.metrics.threshold, 4)]);
  const op = rows.map(r => [names[r.model], pct(r.operating.recall), compact(r.operating.false_positives_per_1000),
    num(r.operating.threshold,4)]);
  el("stage-body").innerHTML = intro("Prueba cronológica · " + integer(state.data.splits.test.rows) + " operaciones · " +
    integer(state.data.splits.test.fraud) + " fraudes · semilla 42") +
    canvas("Curvas de precisión y recuperación para los cuatro modelos", 310) +
    table(["Modelo","AP","ROC-AUC","Precisión","Recuperación","F1","FP/1000","Umbral F1"], mappings, best) +
    caption("AP y ROC-AUC usan puntajes continuos. El resto de esta primera tabla usa el umbral de mayor F1 en validación.") +
    columns('<h3>Umbral operativo seleccionado en validación</h3>' +
      table(["Modelo","Recuperación","FP/1000","Umbral"], op) +
      caption("Objetivo en validación: hasta 10 alertas falsas por mil operaciones legítimas. La tabla mide lo ocurrido en prueba."),
      '<h3>Conteos en prueba con el umbral F1</h3>' +
      table(["Modelo","VP","FP","FN","VN"], rows.map(r => [names[r.model], r.confusion[1][1], r.confusion[0][1],
        r.confusion[1][0], r.confusion[0][0]])));
  animate(3900, (ctx,p) => {
    demoMotion.field(ctx,310,blue);
    const x = 74, y = 235, w = 625, h = 182;
    for (let i=0;i<=5;i++) {
      const yy = y - i*h/5, xx = x + i*w/5;
      line(ctx,x,yy,x+w,yy,"#365464",1);
      label(ctx,i*20+"%",x-12,yy+5,{align:"right",color:dim,size:15});
      label(ctx,i*20+"%",xx,y+23,{align:"center",color:dim,size:15});
    }
    label(ctx,"Precisión",x,29,{color:dim,size:16});
    label(ctx,"Recuperación",x+w/2,y+51,{align:"center",color:dim,size:16});
    rows.forEach((r,i) => {
      box(ctx,735,75+i*42,12,12,colors[i],2);
      label(ctx,names[r.model],757,87+i*42,{size:17});
      const cursor = demoMotion.ease(p,i*.08,.65+i*.10) * (r.curve.length-1);
      const last = Math.floor(cursor);
      const values = r.curve.slice(0,last+1);
      if (last+1 < r.curve.length) {
        const start = r.curve[last], end = r.curve[last+1];
        values.push(start.map((v,k) => v + (end[k]-v)*(cursor-last)));
      }
      ctx.beginPath();
      values.forEach(([rec,pr],j) => j ? ctx.lineTo(x+rec*w,y-pr*h) : ctx.moveTo(x+rec*w,y-pr*h));
      ctx.strokeStyle = colors[i];
      ctx.lineWidth = 2.5;
      ctx.stroke();
    });
  });
}

function timeStage() {
  const timeKeys = ["train_seconds", "validation_seconds", "inference_seconds"];
  const legend = ["Entrenamiento", "Validación", "Inferencia"];
  const colors = [aqua, blue, yellow];
  const rows = state.rows;
  const max = Math.max(.001,...rows.map(r=>timeKeys.reduce((s,k)=>s+r.timing[k],0)));
  const pretrain = rows.find(r => r.model === "hybrid").timing.ae_pretraining_seconds;
  el("stage-body").innerHTML = intro("Segundos de la corrida demostrativa en este equipo. La inferencia incluye el contexto necesario para puntuar toda la partición de prueba.") +
    canvas("Tiempos de entrenamiento, validación e inferencia de los cuatro modelos", 290) +
    table(["Modelo", "Entrenamiento (s)", "Validación (s)", "Inferencia (s)"],
      rows.map(r => [names[r.model], ...timeKeys.map(k=>num(r.timing[k],3))])) +
    caption("El híbrido incluye " + num(pretrain,3) + " s de preentrenamiento AE. Se excluyen lectura del CSV, preprocesamiento general, grafo inicial y SHAP.");
  animate(3900, (ctx,p) => {
    demoMotion.field(ctx,290);
    rows.forEach((r,i) => {
      const y = 51 + i*47;
      label(ctx,names[r.model],34,y+16,{size:18});
      let x = 232;
      timeKeys.forEach((k,j) => {
        const width = r.timing[k]/max*689*demoMotion.ease(p,i*.08,.6+i*.10);
        box(ctx,x,y,width,21,colors[j],0);
        x += width;
      });
      label(ctx,num(timeKeys.reduce((s,k)=>s+r.timing[k],0),2)+" s",x+10,y+16,{size:15,color:dim});
    });
    colors.forEach((color,i) => {
      box(ctx,232+i*216,250,12,12,color,3);
      label(ctx,legend[i],252+i*216,261,{size:17,color:dim});
    });
  });
}

function shapStage() {
  const s = state.shap;
  const captionText = "El grafo y los atributos de los vecinos permanecen fijos. Las contribuciones se refieren al puntaje del híbrido. Las métricas AP y F1 resumen el conjunto de prueba.";
  const outcome = s.label ? (s.predicted ? "Verdadero positivo" : "Falso negativo") :
    (s.predicted ? "Falso positivo" : "Verdadero negativo");
  const height = Math.max(275, 70 + s.local.length*28);
  el("stage-body").innerHTML = intro("Transacción T" + state.graph.target + " · " + outcome + " · umbral F1 de validación: " + num(s.threshold,4)) +
    stats(stat("Valor base",num(s.base,4)),stat("Puntaje del híbrido",num(s.score,4)),stat("Error máximo de la suma",s.residual.toExponential(2))) +
    canvas("Cascada SHAP: las barras muestran qué atributos aumentan o reducen el puntaje", height) +
    caption(captionText) +
    columns('<h3>Contribuciones del caso</h3>' + table(["Grupo","Aporte"],s.local.map(f=>[f.name,(f.value>=0?"+":"")+num(f.value,5)])),
      '<h3>Importancia media en ' + s.sample_count + ' casos aleatorios</h3>' +
      table(["Grupo","Media de |SHAP|"],s.ranking.map(f => [f.name,num(f.value,5)])) +
      caption("Promedio de magnitudes en la muestra explicada. La magnitud indica cuánto influye el grupo y el signo del caso indica en qué dirección."));
  const marks = [s.base];
  s.local.forEach(f=>marks.push(marks.at(-1)+f.value));
  const left = Math.min(...marks) - .013, right = Math.max(...marks) + .013;
  const xpos = value => 340+(value-left)/(right-left)*577;
  animate(6500,(ctx,p) => {
    demoMotion.field(ctx,height,orange);
    label(ctx,"Base " + num(s.base,4),xpos(s.base),27,{size:16,color:dim,align:"center"});
    s.local.forEach((f,i) => {
      const y=46+i*28, x=xpos(marks[i]), end=xpos(marks[i+1]);
      const show=demoMotion.ease(p,i/(s.local.length+1),(i+1)/(s.local.length+1));
      label(ctx,f.name,26,y+15,{size:17});
      if (!show) return;
      const at = x+(end-x)*show;
      box(ctx,Math.min(x,at),y,Math.max(2,Math.abs(at-x)),16,f.value>=0?orange:blue,3);
      if (show === 1 && i < s.local.length-1) line(ctx,end,y+16,end,y+28,"#537487",1);
    });
    if (p > .88) label(ctx,"Puntaje " + num(s.score,4),xpos(s.score),height-13,{size:16,color:aqua,align:"center",bold:true});
  });
}

function show(force = false) {
  const current = state[required[step]];
  const status = state.status === "error" ? state.message :
    state.status === "running" ? state.message :
    state.status === "complete" ? datasets[state.dataset] + " · Demo completa · Semilla 42 · 3 épocas de redes · resultados guardados" :
    pending ? "Iniciando corrida…" : "Demostración con una ventana reducida y una semilla. El paper conserva la evaluación completa.";
  if (el("status").textContent !== status) el("status").textContent = status;
  el("status").classList.toggle("error",state.status === "error");
  const busy = pending || state.status === "running";
  el("start").disabled = busy;
  el("dataset").disabled = busy;
  el("next").disabled = step >= titles.length-1 || !state[required[step+1]];
  el("steps").querySelectorAll("button").forEach((button,i) => {
    if (step === i) button.setAttribute("aria-current","step");
    else button.removeAttribute("aria-current");
    button.disabled = i !== 0 && !state[required[i]];
  });
  const contentKey = [state.run, step, current ? "ready" : state.status,
    step === 2 ? (state.trace ? "trace" : state.trained?.length) : ""].join("/");
  if (!force && lastContent === contentKey) return;
  lastContent = contentKey;
  el("objective").textContent = "Objetivo específico " + (step+1) + " de " + titles.length;
  el("stage-title").textContent = titles[step];
  el("script").textContent = scripts[step];
  stopPlayback();
  if (!current) {
    el("stage-body").innerHTML = '<div class="empty"><strong>' +
      (busy ? "Preparando el experimento" : "Selecciona el dataset para empezar") + '</strong>' +
      intro(busy ? "El panel mostrará cada etapa cuando el motor termine de calcularla." :
        "IEEE-CIS usa los días 30 a 33. PaySim usa los pasos 1 a 7. Los cuatro modelos se entrenan con la misma partición por dataset.") +
      '</div>';
    return;
  }
  [dataStage, graphStage, modelStage, metricStage, timeStage, shapStage][step]();
}

async function refresh() {
  if (fetching || pending) return;
  fetching = true;
  try {
    const response = await fetch("/api/demo/status", {cache:"no-store"});
    if (!response.ok) throw new Error();
    const nextState = await response.json();
    if (pending) return;
    if (nextState.dataset && (nextState.run !== state.run || nextState.status === "running")) {
      el("dataset").value = nextState.dataset;
    }
    state = nextState;
    show();
  } catch {
    if (state.status !== "complete") el("status").textContent = "Esperando conexión al servidor local…";
  } finally {
    fetching = false;
  }
}

el("steps").innerHTML = shortNames.map((name,i) => '<button type="button"><span>' + (i+1) + '</span>' + name + '</button>').join("");
el("steps").querySelectorAll("button").forEach((button,i) => button.addEventListener("click", () => {
  step = i; show(true);
}));
el("next").addEventListener("click", () => { if (step < titles.length-1) { step++; show(true); } });
el("replay").addEventListener("click", () => setPlaying(true, true));
el("play").addEventListener("click", () => {
  if (playback) setPlaying(!playback.running, playback.elapsed === playback.duration);
});
el("position").addEventListener("input", event => {
  if (!playback) return;
  playback.elapsed = playback.duration * Number(event.target.value) / 1000;
  setPlaying(false);
});
el("fullscreen").addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    el("status").textContent = "Tu navegador no habilitó pantalla completa.";
  }
});
el("controls").addEventListener("submit", async ev => {
  ev.preventDefault();
  if (pending || state.status === "running") return;
  const dataset = el("dataset").value;
  pending = true;
  show();
  try {
    const response = await fetch("/api/demo/" + dataset, {method:"POST", headers:{"X-Requested-With":"FraudLab"}});
    if (!response.ok && response.status !== 409) throw new Error((await response.json()).error);
    step = 0; model = "autoencoder";
    state = {status:"running", dataset, message:"Leyendo la ventana de transacciones…"};
  } catch (error) {
    state = {status:"error", message:error.message || "No se pudo iniciar la corrida."};
    step = 0;
  } finally {
    pending = false;
    show(true);
    if (state.status === "running") refresh();
  }
});
show();
refresh();
setInterval(refresh,850);
