"""Preparation, model fitting and prediction used by the live demo."""
import json
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data import TabularPreprocessor, load_dataset, temporal_split
from src.graph import TemporalGraph, build_temporal_entity_graph
from src.graph.subgraphs import IncomingNeighborhoods
from src.models.autoencoder import Autoencoder
from src.models.baseline import TabularBaseline
from src.models.gnn_classifier import GNNFraudClassifier
from src.models.hybrid import HybridGNNAutoencoder
from src.training.gnn_batches import fit_gnn_batches, predict_gnn_batches
from src.training.graph_batches import fit_hybrid_batches, predict_hybrid_batches
from src.training.torch_trainer import fit_autoencoder


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_ORDER = ("baseline", "autoencoder", "gnn", "hybrid")


@dataclass
class PreparedExperiment:
    config: dict
    bundle: Any
    partitions: Any
    features: dict[str, np.ndarray]
    graph_features: dict[str, np.ndarray]
    labels: dict[str, np.ndarray]
    graphs: dict[str, TemporalGraph]
    summary: dict


def split_summary(frame, target: str, time_column: str) -> dict:
    return {
        "rows": int(len(frame)),
        "fraud": int(frame[target].sum()),
        "fraud_rate": float(frame[target].mean()),
        "time_min": int(frame[time_column].min()),
        "time_max": int(frame[time_column].max()),
    }


def output_dir(config: dict, category: str) -> Path:
    path = PROJECT_ROOT / "outputs" / config["experiment"]["name"] / category
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def prepare_experiment(config: dict, max_rows: int | None, sample_mode: str = "prefix") -> PreparedExperiment:
    bundle = load_dataset(config, PROJECT_ROOT, max_rows, sample_mode)
    split_cfg = config["split"]
    partitions = temporal_split(bundle.frame, bundle.time_column, split_cfg["train"], split_cfg["validation"], split_cfg.get("train_before"), split_cfg.get("test_from"))
    excluded = set(config["data"].get("exclude_features", []))
    excluded.update(bundle.metadata.get("excluded_from_features", []))
    excluded.add(bundle.target_column)
    preprocessor = TabularPreprocessor(
        excluded, config["data"].get("missing_threshold", 0.95), tuple(config["data"].get("log_columns", [])),
        config["data"].get("clip_value"), add_missing_indicators=config["data"].get("add_missing_indicators", False),
        categorical_encoding=config["data"].get("categorical_encoding", "frequency"),
        max_categories=config["data"].get("max_categories", 16),
    )
    features = {
        "train": preprocessor.fit_transform(partitions.train),
        "validation": preprocessor.transform(partitions.validation),
        "test": preprocessor.transform(partitions.test),
    }
    graph_features = {
        "train": features["train"],
        "validation": np.concatenate([features["train"], features["validation"]], axis=0),
        "test": np.concatenate([features["train"], features["validation"], features["test"]], axis=0),
    }
    labels = {
        "train": partitions.train[bundle.target_column].to_numpy(dtype=np.int64, copy=True),
        "validation": partitions.validation[bundle.target_column].to_numpy(dtype=np.int64, copy=True),
        "test": partitions.test[bundle.target_column].to_numpy(dtype=np.int64, copy=True),
    }
    for name, values in labels.items():
        if set(np.unique(values)) != {0, 1}:
            raise ValueError(f"{name} must contain both fraud and legitimate transactions; revise temporal coverage")
    graph_cfg = config["graph"]
    graph_frames = {
        "train": partitions.train,
        "validation": pd.concat([partitions.train, partitions.validation], ignore_index=True),
        "test": pd.concat([partitions.train, partitions.validation, partitions.test], ignore_index=True),
    }
    graphs: dict[str, TemporalGraph] = {}
    for name, frame in graph_frames.items():
        graphs[name] = build_temporal_entity_graph(
            frame,
            bundle.time_column,
            graph_cfg["entity_groups"],
            int(graph_cfg["time_window_hours"] * 3600),
            int(graph_cfg["max_previous_neighbors"]),
        )
    summary = {
        "experiment": config["experiment"],
        "source_metadata": bundle.metadata,
        "raw_rows": int(len(bundle.frame)),
        "raw_columns": int(len(bundle.frame.columns)),
        "model_feature_count": int(features["train"].shape[1]),
        "retained_feature_columns": preprocessor.output_columns,
        "splits": {
            "train": split_summary(partitions.train, bundle.target_column, bundle.time_column),
            "validation": split_summary(partitions.validation, bundle.target_column, bundle.time_column),
            "test": split_summary(partitions.test, bundle.target_column, bundle.time_column),
        },
        "feature_shapes": {name: list(values.shape) for name, values in features.items()},
        "graphs": {
            name: {
                "context_nodes": graph.node_count,
                "target_nodes": int(len(features[name])),
                "edges": graph.edge_count,
            }
            for name, graph in graphs.items()
        },
    }
    save_json(output_dir(config, "metrics") / "prepare_summary.json", summary)
    import pickle
    with (output_dir(config, "checkpoints") / "preprocessor.pkl").open("wb") as stream:
        pickle.dump(preprocessor, stream)
    return PreparedExperiment(config, bundle, partitions, features, graph_features, labels, graphs, summary)


def torch_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_model(name, prepared, seed):
    cfg = prepared.config['model']; dim = prepared.features['train'].shape[1]
    if name == 'baseline':
        return TabularBaseline(random_state=seed)
    if name == 'autoencoder':
        model = Autoencoder(dim, cfg['hidden_dimension'], cfg['latent_dimension'], cfg['dropout'], cfg['attention'])
    elif name == 'gnn':
        model = GNNFraudClassifier(dim, cfg['hidden_dimension'], cfg['gnn_layers'], cfg['dropout'])
    else:
        model = HybridGNNAutoencoder(dim, cfg['hidden_dimension'], cfg['latent_dimension'], cfg['gnn_layers'],
                                   cfg['dropout'], cfg['attention'], cfg['normalize_fusion'])
    return model.to(torch_device())


def predict(name, model, prepared, partition):
    size = prepared.config['training']['inference_batch_size']
    if name == 'baseline':
        return model.predict_proba(prepared.features[partition])
    model.eval()
    if name == 'autoencoder':
        values = prepared.features[partition]; result = []
        with torch.no_grad():
            for start in range(0, len(values), size):
                x = torch.as_tensor(values[start:start + size], device=torch_device())
                result.append((x - model(x)[0]).abs().mean(1).cpu().numpy())
        return np.concatenate(result)
    x = prepared.graph_features[partition]
    index = IncomingNeighborhoods(prepared.graphs[partition].edge_index, len(x))
    targets = np.arange(len(x) - len(prepared.labels[partition]), len(x))
    function = predict_hybrid_batches if name == 'hybrid' else predict_gnn_batches
    logits = function(model, x, index, targets, prepared.config['model']['gnn_layers'], size)
    return torch.sigmoid(torch.from_numpy(logits)).numpy()


def fit_one(name, model, prepared, epochs):
    cfg = prepared.config['training']; device = torch_device()
    if name == 'baseline':
        tick = time.perf_counter()
        model.fit(prepared.features['train'], prepared.labels['train'])
        return [], {'train_seconds': time.perf_counter() - tick, 'validation_seconds': 0.0}
    if name in ('autoencoder', 'hybrid'):
        ae = model if name == 'autoencoder' else model.autoencoder
        steps = epochs if name == 'autoencoder' else cfg['ae_pretrain_epochs']
        pretraining = None
        if steps:
            pretraining = fit_autoencoder(ae,
                torch.as_tensor(prepared.features['train'], device=device), torch.as_tensor(prepared.labels['train'], device=device),
                steps, cfg['learning_rate'], torch.as_tensor(prepared.features['validation'], device=device),
                torch.as_tensor(prepared.labels['validation'], device=device), cfg['batch_size'], cfg['early_stopping_patience'])
        if name == 'autoencoder':
            return pretraining.history, {**pretraining.timing, 'best_epoch': pretraining.best_epoch}
    function = fit_hybrid_batches if name == 'hybrid' else fit_gnn_batches
    training, timing = function(model, prepared, epochs, cfg['batch_size'], cfg['inference_batch_size'])
    timing['best_epoch'] = training.best_epoch
    if name == 'hybrid' and pretraining is not None:
        timing['ae_pretraining_seconds'] = pretraining.timing['train_seconds']
        timing['train_seconds'] += pretraining.timing['train_seconds']
        timing['validation_seconds'] += pretraining.timing['validation_seconds']
    return training.history, timing
