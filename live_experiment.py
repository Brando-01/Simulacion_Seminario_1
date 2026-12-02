"""Small, reproducible exhibition run using the thesis model implementations."""

from datetime import datetime
import json
import math
import time
from uuid import uuid4

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_curve

from experiment_core import (
    MODEL_ORDER, PROJECT_ROOT, fit_one, make_model, predict, prepare_experiment,
    save_json, torch_device,
)
from src.evaluation.metrics import (
    classification_metrics, select_f1_threshold, select_threshold_at_fp_budget,
)
from src.explainability.conditional_shap import explain_target, feature_groups
from src.graph.subgraphs import IncomingNeighborhoods
from src.training.gnn_batches import synchronize
from src.utils import set_global_seed


SEED = 42
EPOCHS = 3
DAY = 86_400
DATASETS = ("ieee", "paysim")


def demo_config(dataset, run, data_root):
    if dataset not in DATASETS:
        raise ValueError("Dataset desconocido.")
    config_file = PROJECT_ROOT / "configs" / f"{dataset}.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["experiment"]["name"] = f"{run}/{dataset}/prepared"
    keys = ("transaction_path", "identity_path") if dataset == "ieee" else ("path",)
    for key in keys:
        relative = config["data"][key].removeprefix("data/raw/")
        config["data"][key] = str(data_root / relative)
    return config


def characterize(prepared, dataset):
    frame = prepared.bundle.frame
    target = prepared.bundle.target_column
    time_column = prepared.bundle.time_column
    amount = "TransactionAmt" if dataset == "ieee" else "amount"
    scale = DAY if dataset == "ieee" else 3600
    counts = frame.groupby(frame[time_column] // scale)[target].agg(["size", "sum"])
    missing = frame.isna().mean().nlargest(4)
    return {
        "rows": len(frame), "columns": len(frame.columns),
        "features": prepared.summary["model_feature_count"],
        "missing": [{"name": name, "rate": float(rate)} for name, rate in missing.items()],
        "periods": [{"period": int(i), "rows": int(r["size"]), "fraud": int(r["sum"])}
                    for i, r in counts.iterrows()],
        "samples": [{"time": float(row[time_column]) / scale,
                     "amount": float(row[amount]), "fraud": int(row[target])}
                    for _, row in prepared.partitions.train.head(5).iterrows()],
        "splits": prepared.summary["splits"],
    }


def graph_case(prepared):
    features = prepared.graph_features["test"]
    graph = prepared.graphs["test"]
    start = len(features) - len(prepared.labels["test"])
    index = IncomingNeighborhoods(graph.edge_index, len(features))
    counts = np.diff(index.pointer)[start:]
    local = int(np.argmax(counts))
    target = start + local
    depth = prepared.config["model"]["gnn_layers"]
    subgraph = index.extract(np.array([target]), depth)
    direct = set(index.sources[index.pointer[target]:index.pointer[target + 1]].tolist())
    visible = direct | {target}
    timestamps = np.concatenate([
        getattr(prepared.partitions, part)[prepared.bundle.time_column].to_numpy()
        for part in ("train", "validation", "test")
    ])
    shown = sorted(direct, reverse=True)[:5]
    links = [(node, target) for node in shown]
    for node in shown:
        parents = index.sources[index.pointer[node]:index.pointer[node + 1]]
        links.extend((int(parent), node) for parent in sorted(parents, reverse=True)[:2])
    return index, target, local, {
        "target": target,
        "nodes": [{"id": int(i), "seconds_ago": int(timestamps[target] - timestamps[i])}
                  for i in sorted(visible)],
        "edges": [[int(i), target] for i in sorted(direct)],
        "totals": prepared.summary["graphs"], "ancestor_nodes": len(subgraph.nodes) - 1,
        "incoming": len(direct), "hours": prepared.config["graph"]["time_window_hours"],
        "neighbor_cap": prepared.config["graph"]["max_previous_neighbors"],
        "message_edges": links,
    }


def autoencoder_trace(model, inputs, columns):
    """Capture a readable slice of the trained AE's actual forward pass."""
    attended = []
    hidden = []
    expanded = []
    handles = [
        model.encoder[0].register_forward_pre_hook(lambda _, args: attended.append(args[0][0])),
        model.encoder[2].register_forward_hook(lambda _, args, values: hidden.append(values[0])),
        model.decoder[1].register_forward_hook(lambda _, args, values: expanded.append(values[0])),
    ]
    try:
        reconstruction, latent = model(inputs)
    finally:
        for handle in handles:
            handle.remove()
    x = inputs[0]
    y = reconstruction[0]
    features = (x - y).abs().topk(min(7, x.numel())).indices
    vectors = [attended[0], hidden[0], latent[0], expanded[0], y]
    # Keep corresponding input/output coordinates, and include the same coordinates
    # in the displayed matrices. Other units still contribute to the forward pass.
    selection = [features, hidden[0].abs().topk(9).indices,
                 latent[0].abs().topk(5).indices, expanded[0].abs().topk(9).indices, features]
    linear = [model.encoder[0], model.encoder[3], model.decoder[0], model.decoder[2]]
    layers = [{"width": vector.numel(), "values": vector[indices].cpu().tolist()}
              for vector, indices in zip(vectors, selection)]
    weights = [layer.weight[dest][:, source].cpu().tolist()
               for layer, source, dest in zip(linear, selection, selection[1:])]
    return reconstruction, latent, {
        "features": [columns[i] for i in features.tolist()],
        "original": x[features].cpu().tolist(),
        "layers": layers,
        "weights": weights,
    }


def model_trace(models, prepared, index, target, scores):
    features = prepared.graph_features["test"]
    columns = prepared.summary["retained_feature_columns"]
    means = index.mean_features(features)
    depth = prepared.config["model"]["gnn_layers"]
    batch = index.extract(np.array([target]), depth)
    device = torch_device()
    x = torch.as_tensor(features[batch.nodes], device=device)
    edges = torch.as_tensor(batch.edge_index, device=device)
    mean = torch.as_tensor(means[batch.nodes], device=device)
    pos = int(batch.target_positions[0])
    with torch.inference_mode():
        ae = models["autoencoder"].eval()
        reconstruction, latent, ae_scene = autoencoder_trace(ae, x[pos:pos + 1], columns)
        gnn = models["gnn"].eval()
        first = []
        capture = gnn.encoder.dropout.register_forward_hook(lambda _, args, values: first.append(values[pos, :8]))
        try:
            standalone = gnn.encoder(x, edges, mean)[pos]
        finally:
            capture.remove()
        hybrid = models["hybrid"].eval()
        out = hybrid(x, edges, mean)
        hybrid_score = float(out["logits"][pos].sigmoid())
        original = x[pos].cpu().numpy()
        rebuilt = reconstruction[0].cpu().numpy()
    if not (np.isclose(hybrid_score, scores["hybrid"], atol=1e-6) and
            np.isclose(np.abs(original - rebuilt).mean(), scores["autoencoder"], atol=1e-6)):
        raise ValueError("La traza visual no coincide con los puntajes de prueba.")
    chosen = np.argsort(np.abs(original - rebuilt))[::-1][:5]
    return {
        "columns": len(columns), "latent": latent[0].cpu().tolist(),
        "reconstruction": [{"name": columns[i], "input": float(original[i]),
                            "reconstructed": float(rebuilt[i])} for i in chosen],
        "gnn": standalone[:12].cpu().tolist(),
        "mean": means[target, :8].tolist(),
        "gnn_first": first[0].cpu().tolist(),
        "autoencoder_scene": ae_scene,
        "fusion": [int(out["latent"].shape[1]), int(out["graph_embedding"].shape[1]),
                   int(out["tabular_embedding"].shape[1]), 1],
        "hybrid_mae": float(out["reconstruction_error"][pos]),
        "branch_vectors": [out[key][pos, :12].cpu().tolist()
                           for key in ("latent", "graph_embedding", "tabular_embedding")],
        "scores": scores,
    }


def explain(model, prepared, index, target, local, scores, threshold, publish):
    train = prepared.features["train"]
    x = prepared.graph_features["test"]
    labels = prepared.labels["test"]
    depth = prepared.config["model"]["gnn_layers"]
    names, groups = feature_groups(prepared.summary["retained_feature_columns"])
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(labels), min(4, len(labels)), replace=False).tolist()
    background = train[rng.choice(len(train), min(8, len(train)), replace=False)]
    means = index.mean_features(x)
    start = target - local
    selected = list(dict.fromkeys([local, *sample]))
    explained = {}
    for count, i in enumerate(selected, 1):
        publish(message=f"SHAP · calculando caso {count} de {len(selected)}")
        values, base, score, residual = explain_target(
            model, x, index, means, start + i, depth, background, groups, names,
            seed=SEED, permutations=3,
        )
        if not np.isclose(score, scores[i], atol=1e-6):
            raise ValueError("El score de SHAP difiere del score evaluado.")
        explained[i] = (values, base, score, residual)
    values, base, score, _ = explained[local]
    order = np.argsort(-np.abs(values))[:8]
    contributions = [{"name": names[i], "value": float(values[i])} for i in order]
    if len(order) < len(names):
        contributions.append({"name": f"Otros {len(names) - len(order)} grupos",
                              "value": float(values.sum() - values[order].sum())})
    mean_effects = np.abs([explained[i][0] for i in sample]).mean(axis=0)
    ranking = np.argsort(-mean_effects)[:8]
    return {
        "base": base, "score": score, "local": contributions,
        "threshold": threshold, "label": int(labels[local]), "groups": len(names),
        "predicted": int(scores[local] >= threshold), "sample_count": len(sample),
        "ranking": [{"name": names[i], "value": float(mean_effects[i])} for i in ranking],
        "residual": max(record[3] for record in explained.values()),
    }


def evaluate_model(name, model, prepared, threshold, operating_threshold, timing):
    synchronize(torch_device())
    tick = time.perf_counter()
    scores = predict(name, model, prepared, "test")
    synchronize(torch_device())
    timing["inference_seconds"] = time.perf_counter() - tick
    labels = prepared.labels["test"]
    metrics = classification_metrics(labels, scores, threshold)
    operating = classification_metrics(labels, scores, operating_threshold)
    operating["threshold"] = operating_threshold if math.isfinite(operating_threshold) else None
    decision = scores >= threshold
    p, r, _ = precision_recall_curve(labels, scores)
    sample = np.unique(np.linspace(0, len(p) - 1, min(220, len(p)), dtype=int))
    return {
        "model": name, "metrics": metrics, "operating": operating, "timing": timing,
        "curve": [[float(r[i]), float(p[i])] for i in sample],
        "confusion": confusion_matrix(labels, decision, labels=[0, 1]).tolist(),
    }, scores


def run_demo(dataset, publish, *, data_root=None):
    torch.set_num_threads(4)
    run = f"demo_{dataset}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    output = PROJECT_ROOT / "outputs" / run
    config = demo_config(dataset, run, data_root or PROJECT_ROOT / "data" / "raw")
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "config.json", config)
    publish(run=run, phase=0, message="Leyendo CSV y ajustando transformaciones con entrenamiento")
    prepared = prepare_experiment(config, None, "window")
    data = characterize(prepared, dataset)
    publish(data=data, phase=1, message="Extrayendo el historial del nodo objetivo")
    index, target, local, graph = graph_case(prepared)
    publish(graph=graph, phase=2, message="Entrenando los cuatro modelos")
    models, decisions, timings = {}, {}, {}
    for name in MODEL_ORDER:
        publish(message=f"Entrenando {name} · semilla {SEED}")
        set_global_seed(SEED)
        model = make_model(name, prepared, SEED)
        _, timing = fit_one(name, model, prepared, EPOCHS)
        synchronize(torch_device())
        tick = time.perf_counter()
        validation = predict(name, model, prepared, "validation")
        synchronize(torch_device())
        timing["validation_seconds"] += time.perf_counter() - tick
        labels = prepared.labels["validation"]
        decisions[name] = (select_f1_threshold(labels, validation),
                           select_threshold_at_fp_budget(labels, validation, 10))
        models[name], timings[name] = model, timing
        publish(trained=list(models))
    publish(phase=3, message="Evaluando prueba con los umbrales fijados en validación")
    rows, scores = [], {}
    for name in MODEL_ORDER:
        row, scores[name] = evaluate_model(name, models[name], prepared, *decisions[name], timings[name])
        rows.append(row)
    trace = model_trace(models, prepared, index, target, {n: float(s[local]) for n, s in scores.items()})
    publish(rows=rows, trace=trace, phase=5, message="Preparando explicaciones del híbrido")
    shap = explain(models["hybrid"], prepared, index, target, local, scores["hybrid"], decisions["hybrid"][0], publish)
    report = {"dataset": dataset, "run": run, "seed": SEED, "epochs": EPOCHS,
              "data": data, "graph": graph, "trace": trace, "rows": rows, "shap": shap}
    save_json(output / "demo_report.json", report)
    publish(shap=shap, phase=6, message="Corrida demostrativa guardada")
