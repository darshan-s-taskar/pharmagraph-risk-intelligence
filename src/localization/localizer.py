"""Counterfeit source localization by ranking plausible upstream actors."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import load_config


GROUND_TRUTH_FORBIDDEN_OPERATIONAL = {
    "true_source_node_id",
    "is_true_source",
    "batch_authenticity",
    "attack_types",
    "inspection_priority",
    "node_risk_label",
}
PROFILE_FEATURES = [
    "embedding_similarity",
    "actor_risk",
    "violation_signal",
    "path_proximity",
    "on_path",
]
NORMALIZED_FEATURES = [
    "actor_risk",
    "violation_signal",
    "path_proximity",
    "path_connection_count",
]
LIMITATIONS = [
    "Synthetic dataset",
    "Single prototype seed",
    "Only 20 counterfeit test batches",
    "Source-localization scoring is heuristic fusion over learned and operational evidence",
    "Bayesian source baseline is deferred to the paper phase",
]


def load_localization_inputs(config: dict[str, Any]) -> dict[str, Any]:
    """Load Day 11 localization inputs without attack manifests."""
    data_dir = Path(config["paths"]["data_dir"])
    paths = {
        "events": data_dir / "events.csv",
        "nodes": data_dir / "nodes.csv",
        "supply_edges": data_dir / "supply_edges.csv",
        "violations": data_dir / "violations.csv",
        "entity_index": data_dir / "entity_index.csv",
        "entity_embeddings": data_dir / "entity_embeddings.pt",
        "batch_risk_scores": data_dir / "batch_risk_scores.csv",
        "batch_splits": data_dir / "batch_splits.csv",
        "labels_batches": data_dir / "labels_batches.csv",
    }
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required localization input not found ({name}): {path}")
    gnn_json_path = Path(config["paths"]["results_dir"]) / "gnn_sage.json"
    embeddings = torch.load(paths["entity_embeddings"], map_location="cpu", weights_only=False)
    return {
        "events": pd.read_csv(paths["events"]),
        "nodes": pd.read_csv(paths["nodes"]),
        "supply_edges": pd.read_csv(paths["supply_edges"]),
        "violations": pd.read_csv(paths["violations"]),
        "entity_index": pd.read_csv(paths["entity_index"]),
        "embeddings": embeddings,
        "batch_risk_scores": pd.read_csv(paths["batch_risk_scores"]),
        "batch_splits": pd.read_csv(paths["batch_splits"]),
        "labels_batches": pd.read_csv(
            paths["labels_batches"],
            usecols=[
                "batch_id",
                "batch_authenticity",
                "true_source_node_id",
                "attack_types",
            ],
        ),
        "gnn_sage": json.loads(gnn_json_path.read_text(encoding="utf-8"))
        if gnn_json_path.exists()
        else {},
    }


def validate_localization_inputs(inputs: dict[str, Any]) -> None:
    """Validate required localization inputs and value domains."""
    events = inputs["events"]
    nodes = inputs["nodes"]
    edges = inputs["supply_edges"]
    violations = inputs["violations"]
    entity_index = inputs["entity_index"]
    risk_scores = inputs["batch_risk_scores"]
    splits = inputs["batch_splits"]
    labels = inputs["labels_batches"]
    embeddings = _embedding_tensor(inputs["embeddings"])

    _require_columns(events, "events", ["event_id", "batch_id", "timestamp", "node_id"])
    _require_columns(nodes, "nodes", ["node_id", "role"])
    _require_columns(edges, "supply_edges", ["source", "target", "source_role", "target_role"])
    _require_columns(
        violations,
        "violations",
        ["batch_id", "node_id", "severity", "event_id", "related_event_id"],
    )
    _require_columns(entity_index, "entity_index", ["graph_index", "entity_id", "entity_type"])
    _require_columns(
        risk_scores,
        "batch_risk_scores",
        ["batch_id", "graph_index", "split", "gnn_risk_score", "gnn_prediction"],
    )
    _require_columns(splits, "batch_splits", ["batch_id", "split"])
    _require_columns(
        labels,
        "labels_batches",
        ["batch_id", "batch_authenticity", "true_source_node_id", "attack_types"],
    )

    for name, dataframe in [
        ("nodes", nodes),
        ("entity_index", entity_index),
        ("batch_risk_scores", risk_scores),
        ("batch_splits", splits),
        ("labels_batches", labels),
    ]:
        id_column = "node_id" if name == "nodes" else "batch_id"
        if name == "entity_index":
            id_column = "entity_id"
        if dataframe[id_column].duplicated().any():
            raise ValueError(f"{name} contains duplicate {id_column} values.")

    if set(risk_scores["batch_id"]) != set(splits["batch_id"]):
        raise ValueError("batch_risk_scores and batch_splits must contain the same batches.")
    if set(risk_scores["batch_id"]) != set(labels["batch_id"]):
        raise ValueError("batch_risk_scores and labels_batches must contain the same batches.")
    if not set(risk_scores["gnn_prediction"]).issubset({0, 1}):
        raise ValueError("gnn_prediction must contain only 0 and 1.")
    risk_values = pd.to_numeric(risk_scores["gnn_risk_score"], errors="coerce")
    if risk_values.isna().any() or not np.isfinite(risk_values.to_numpy()).all():
        raise ValueError("gnn_risk_score must be finite.")
    if not risk_values.between(0.0, 1.0).all():
        raise ValueError("gnn_risk_score must be between 0 and 1.")
    if embeddings.ndim != 2 or not torch.isfinite(embeddings).all():
        raise ValueError("Entity embeddings must be a finite 2D tensor.")
    graph_indices = entity_index["graph_index"].astype(int)
    if graph_indices.duplicated().any():
        raise ValueError("entity_index graph_index values must be unique.")
    if graph_indices.min() < 0 or graph_indices.max() >= int(embeddings.shape[0]):
        raise ValueError("entity_index graph_index values exceed embedding rows.")


def validate_scoring_profiles(config: dict[str, Any]) -> None:
    """Validate non-negative scoring profile weights summing to one."""
    for profile in config["localization"]["scoring_profiles"]:
        missing = [feature for feature in PROFILE_FEATURES if feature not in profile]
        if missing:
            raise ValueError(f"Scoring profile {profile.get('name')} missing weights: {missing}")
        weights = [float(profile[feature]) for feature in PROFILE_FEATURES]
        if any(weight < 0 for weight in weights):
            raise ValueError(f"Scoring profile {profile.get('name')} has negative weights.")
        if abs(sum(weights) - 1.0) > 1e-8:
            raise ValueError(f"Scoring profile {profile.get('name')} weights must sum to 1.0.")


def build_batch_path(batch_events: pd.DataFrame) -> list[str]:
    """Build chronological unique actor path for one batch."""
    if batch_events.empty:
        return []
    ordered = batch_events.copy()
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], errors="coerce")
    ordered = ordered.sort_values(["timestamp", "event_id"])
    path: list[str] = []
    for node_id in ordered["node_id"].fillna("").astype(str):
        node_id = node_id.strip()
        if node_id and node_id not in path:
            path.append(node_id)
    return path


def build_candidate_set(
    batch_id: str,
    events_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    supply_edges_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Generate plausible source candidates without reading source labels."""
    roles = nodes_df.set_index("node_id")["role"].astype(str).to_dict()
    eligible_roles = set(config["localization"]["candidate_roles"])
    batch_events = events_df.loc[events_df["batch_id"] == batch_id]
    path = build_batch_path(batch_events)
    path_set = set(path)
    path_index = {node_id: index for index, node_id in enumerate(path)}

    rows: dict[str, dict[str, Any]] = {}
    for node_id in path:
        role = roles.get(node_id, "")
        if role in eligible_roles:
            rows[node_id] = {
                "batch_id": batch_id,
                "candidate_node_id": node_id,
                "candidate_role": role,
                "on_path": 1.0,
                "first_path_index": int(path_index[node_id]),
                "path_connection_count": 0.0,
            }

    upstream = supply_edges_df.loc[
        supply_edges_df["target"].astype(str).isin(path_set)
        & supply_edges_df["source_role"].astype(str).isin(eligible_roles)
    ].copy()
    if not upstream.empty:
        counts = (
            upstream.groupby("source")["target"]
            .nunique()
            .reset_index(name="path_connection_count")
            .sort_values(["path_connection_count", "source"], ascending=[False, True])
        )
        limit = int(config["localization"]["nearby_candidate_limit"])
        for record in counts.head(limit).to_dict("records"):
            node_id = str(record["source"])
            if node_id in rows:
                rows[node_id]["path_connection_count"] = float(record["path_connection_count"])
                continue
            role = roles.get(node_id, "")
            if role in eligible_roles:
                rows[node_id] = {
                    "batch_id": batch_id,
                    "candidate_node_id": node_id,
                    "candidate_role": role,
                    "on_path": 0.0,
                    "first_path_index": -1,
                    "path_connection_count": float(record["path_connection_count"]),
                }

    minimum = int(config["localization"]["minimum_candidate_count"])
    if len(rows) < minimum:
        expansion_targets = [path[-1]] if path else []
        expansion_targets.extend(
            node_id
            for node_id in path
            if roles.get(node_id, "") in {"warehouse", "distributor"}
        )
        expansion_edges = supply_edges_df.loc[
            supply_edges_df["target"].astype(str).isin(set(expansion_targets))
            & supply_edges_df["source_role"].astype(str).isin(eligible_roles)
        ].copy()
        if not expansion_edges.empty:
            expansion_counts = (
                expansion_edges.groupby("source")["target"]
                .nunique()
                .reset_index(name="path_connection_count")
                .sort_values(["path_connection_count", "source"], ascending=[False, True])
            )
            for record in expansion_counts.to_dict("records"):
                if len(rows) >= minimum:
                    break
                node_id = str(record["source"])
                if node_id in rows:
                    continue
                role = roles.get(node_id, "")
                if role in eligible_roles:
                    rows[node_id] = {
                        "batch_id": batch_id,
                        "candidate_node_id": node_id,
                        "candidate_role": role,
                        "on_path": 0.0,
                        "first_path_index": -1,
                        "path_connection_count": float(record["path_connection_count"]),
                    }

    candidates = pd.DataFrame(rows.values())
    if candidates.empty:
        return pd.DataFrame(
            columns=[
                "batch_id",
                "candidate_node_id",
                "candidate_role",
                "on_path",
                "first_path_index",
                "path_connection_count",
            ]
        )
    return candidates.sort_values(
        ["on_path", "first_path_index", "path_connection_count", "candidate_node_id"],
        ascending=[False, True, False, True],
    ).reset_index(drop=True)


def build_actor_risk_scores(
    events_df: pd.DataFrame,
    risk_scores_df: pd.DataFrame,
    reference_splits: list[str],
) -> pd.DataFrame:
    """Build actor-batch risk history from configured reference splits only."""
    handled = events_df[["node_id", "batch_id"]].drop_duplicates().rename(
        columns={"node_id": "actor_node_id"}
    )
    merged = handled.merge(
        risk_scores_df[["batch_id", "split", "gnn_risk_score"]],
        on="batch_id",
        how="inner",
    )
    merged = merged.loc[merged["split"].isin(reference_splits)].copy()
    merged["gnn_risk_score"] = pd.to_numeric(merged["gnn_risk_score"], errors="coerce")
    return merged.sort_values(["actor_node_id", "batch_id"]).reset_index(drop=True)


def compute_candidate_features(
    batch_id: str,
    candidates_df: pd.DataFrame,
    events_df: pd.DataFrame,
    violations_df: pd.DataFrame,
    actor_risk_history_df: pd.DataFrame,
    entity_index_df: pd.DataFrame,
    embeddings: torch.Tensor | dict[str, Any],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Compute learned and operational candidate features without source labels."""
    if candidates_df.empty:
        return candidates_df.copy()
    embeddings_tensor = _embedding_tensor(embeddings)
    entity_lookup = _entity_graph_index_lookup(entity_index_df)
    batch_embedding = _embedding_for_entity(batch_id, entity_lookup, embeddings_tensor)
    path = build_batch_path(events_df.loc[events_df["batch_id"] == batch_id])
    anchor_index = _anchor_path_index(batch_id, path, events_df, violations_df)
    event_node_lookup = events_df.set_index("event_id")["node_id"].astype(str).to_dict()
    batch_violations = violations_df.loc[violations_df["batch_id"] == batch_id].copy()
    median_risk = (
        float(actor_risk_history_df["gnn_risk_score"].median())
        if not actor_risk_history_df.empty
        else 0.5
    )

    rows: list[dict[str, Any]] = []
    for candidate in candidates_df.to_dict("records"):
        candidate_id = str(candidate["candidate_node_id"])
        actor_embedding = _embedding_for_entity(candidate_id, entity_lookup, embeddings_tensor)
        actor_history = actor_risk_history_df.loc[
            (actor_risk_history_df["actor_node_id"] == candidate_id)
            & (actor_risk_history_df["batch_id"] != batch_id)
        ]
        actor_risk = (
            float(actor_history["gnn_risk_score"].mean())
            if not actor_history.empty
            else median_risk
        )
        violation_signal = _candidate_violation_signal(
            candidate_id,
            batch_violations,
            event_node_lookup,
            config["localization"]["severity_weights"],
        )
        first_index = int(candidate["first_path_index"])
        path_proximity = (
            _path_proximity(first_index, anchor_index)
            if float(candidate["on_path"]) == 1.0 and first_index >= 0
            else 0.0
        )
        row = dict(candidate)
        row.update(
            {
                "embedding_similarity": _cosine_similarity_01(batch_embedding, actor_embedding),
                "actor_risk": actor_risk,
                "violation_signal": violation_signal,
                "path_proximity": path_proximity,
            }
        )
        rows.append(row)
    features = pd.DataFrame(rows)
    for column in NORMALIZED_FEATURES:
        features[f"{column}_normalized"] = _minmax_or_half(features[column].astype(float))
    if not np.isfinite(features.select_dtypes(include=[np.number]).to_numpy()).all():
        raise ValueError("Candidate features contain NaN or infinity.")
    return features


def rank_candidates(
    candidate_features_df: pd.DataFrame,
    profile: dict[str, Any],
) -> pd.DataFrame:
    """Score and rank candidates under one frozen scoring profile."""
    _validate_profile(profile)
    ranked = candidate_features_df.copy()
    if ranked.empty:
        return ranked
    ranked["final_score"] = (
        float(profile["embedding_similarity"]) * ranked["embedding_similarity"].astype(float)
        + float(profile["actor_risk"]) * ranked["actor_risk_normalized"].astype(float)
        + float(profile["violation_signal"]) * ranked["violation_signal_normalized"].astype(float)
        + float(profile["path_proximity"]) * ranked["path_proximity_normalized"].astype(float)
        + float(profile["on_path"]) * ranked["on_path"].astype(float)
    )
    if not np.isfinite(ranked["final_score"].to_numpy()).all():
        raise ValueError("Candidate final scores contain NaN or infinity.")
    ranked["selected_profile"] = str(profile["name"])
    ranked = ranked.sort_values(
        ["final_score", "on_path", "embedding_similarity", "candidate_node_id"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    return ranked


def evaluate_rankings(
    rankings_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    top_k: list[int],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate true-source ranks for counterfeit batches."""
    if rankings_df.empty:
        per_batch = pd.DataFrame()
        return _aggregate_per_batch(per_batch, top_k), per_batch
    labels = labels_df.set_index("batch_id")
    rows: list[dict[str, Any]] = []
    for batch_id, group in rankings_df.groupby("batch_id", sort=True):
        true_source = str(labels.loc[batch_id, "true_source_node_id"])
        matches = group.loc[group["candidate_node_id"] == true_source]
        true_rank = int(matches["rank"].iloc[0]) if not matches.empty else None
        row: dict[str, Any] = {
            "split": str(group["split"].iloc[0]),
            "batch_id": batch_id,
            "candidate_count": int(len(group)),
            "true_source_node_id": true_source,
            "true_source_rank": true_rank,
            "reciprocal_rank": 0.0 if true_rank is None else float(1.0 / true_rank),
            "selected_profile": str(group["selected_profile"].iloc[0]),
            "candidate_covered": bool(true_rank is not None),
        }
        for k in top_k:
            row[f"top{k}_hit"] = int(true_rank is not None and true_rank <= int(k))
        rows.append(row)
    per_batch = pd.DataFrame(rows)
    return _aggregate_per_batch(per_batch, top_k), per_batch


def compute_expected_random_baseline(
    per_batch_df: pd.DataFrame,
    top_k: list[int],
) -> dict[str, float]:
    """Compute deterministic expected uniform-random ranking metrics."""
    if per_batch_df.empty:
        return {
            **{f"random_top{k}_accuracy": 0.0 for k in top_k},
            "random_mrr": 0.0,
        }
    candidate_counts = per_batch_df["candidate_count"].astype(int).to_numpy()
    result = {
        f"random_top{k}_accuracy": float(np.mean([min(int(k), n) / n for n in candidate_counts]))
        for k in top_k
    }
    result["random_mrr"] = float(np.mean([_harmonic_number(n) / n for n in candidate_counts]))
    return result


def select_profile(validation_results_df: pd.DataFrame) -> str:
    """Select scoring profile using validation metrics only."""
    if validation_results_df.empty:
        raise ValueError("No validation profile results supplied.")
    ranked = validation_results_df.copy()
    ranked["_profile_order"] = np.arange(len(ranked))
    best = ranked.sort_values(
        ["top3_accuracy", "mrr", "top1_accuracy", "_profile_order"],
        ascending=[False, False, False, True],
    ).iloc[0]
    return str(best["profile"])


def build_operational_suspects(
    risk_scores_df: pd.DataFrame,
    ranked_by_batch: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build source suspects for GNN-predicted positive batches without labels."""
    columns = [
        "batch_id",
        "batch_risk_score",
        "rank",
        "suspect_node_id",
        "suspect_role",
        "suspect_score",
        "on_path",
        "embedding_similarity",
        "actor_risk",
        "violation_signal",
        "path_proximity",
        "evidence_summary",
    ]
    flagged = risk_scores_df.loc[risk_scores_df["gnn_prediction"] == 1].copy()
    rows: list[dict[str, Any]] = []
    for batch in flagged.sort_values("batch_id").to_dict("records"):
        batch_id = str(batch["batch_id"])
        ranking = ranked_by_batch.get(batch_id)
        if ranking is None or ranking.empty:
            continue
        for candidate in ranking.to_dict("records"):
            rows.append(
                {
                    "batch_id": batch_id,
                    "batch_risk_score": float(batch["gnn_risk_score"]),
                    "rank": int(candidate["rank"]),
                    "suspect_node_id": candidate["candidate_node_id"],
                    "suspect_role": candidate["candidate_role"],
                    "suspect_score": float(candidate["final_score"]),
                    "on_path": float(candidate["on_path"]),
                    "embedding_similarity": float(candidate["embedding_similarity"]),
                    "actor_risk": float(candidate["actor_risk"]),
                    "violation_signal": float(candidate["violation_signal"]),
                    "path_proximity": float(candidate["path_proximity"]),
                    "evidence_summary": _evidence_summary(candidate),
                }
            )
    suspects = pd.DataFrame(rows, columns=columns)
    forbidden = GROUND_TRUTH_FORBIDDEN_OPERATIONAL.intersection(suspects.columns)
    if forbidden:
        raise ValueError(f"Operational suspects contain ground truth fields: {sorted(forbidden)}")
    return suspects


def run_localization(config: dict[str, Any]) -> dict[str, Any]:
    """Run validation-selected source localization and save all outputs."""
    validate_scoring_profiles(config)
    inputs = load_localization_inputs(config)
    inputs["_config"] = config
    inputs["_candidate_config"] = {
        "nearby_candidate_limit": int(config["localization"]["nearby_candidate_limit"]),
        "minimum_candidate_count": int(config["localization"]["minimum_candidate_count"]),
    }
    validate_localization_inputs(inputs)
    localization_config = config["localization"]
    top_k = [int(value) for value in localization_config["top_k"]]
    embeddings = _embedding_tensor(inputs["embeddings"])
    actor_risk_history = build_actor_risk_scores(
        inputs["events"],
        inputs["batch_risk_scores"],
        list(localization_config["actor_risk_reference_splits"]),
    )
    labels_with_splits = inputs["labels_batches"].merge(
        inputs["batch_splits"],
        on="batch_id",
        validate="one_to_one",
    )
    validation_batches = _counterfeit_batches(labels_with_splits, "val")
    test_batches = _counterfeit_batches(labels_with_splits, "test")

    validation_rows: list[dict[str, Any]] = []
    validation_rankings_by_profile: dict[str, pd.DataFrame] = {}
    validation_per_batch_by_profile: dict[str, pd.DataFrame] = {}
    for profile in localization_config["scoring_profiles"]:
        rankings = _rank_batches_for_profile(
            validation_batches,
            "val",
            profile,
            inputs,
            actor_risk_history,
            embeddings,
            include_truth=True,
        )
        metrics, per_batch = evaluate_rankings(rankings, inputs["labels_batches"], top_k)
        validation_rankings_by_profile[str(profile["name"])] = rankings
        validation_per_batch_by_profile[str(profile["name"])] = per_batch
        validation_rows.append(
            {
                "profile": str(profile["name"]),
                "candidate_coverage": metrics["candidate_coverage"],
                "top1_accuracy": metrics["top1_accuracy"],
                "top3_accuracy": metrics["top3_accuracy"],
                "top5_accuracy": metrics["top5_accuracy"],
                "mrr": metrics["mean_reciprocal_rank"],
            }
        )
    validation_results = pd.DataFrame(validation_rows)
    selected_profile_name = select_profile(validation_results)
    validation_results["selected"] = validation_results["profile"] == selected_profile_name
    selected_profile = next(
        profile
        for profile in localization_config["scoring_profiles"]
        if str(profile["name"]) == selected_profile_name
    )

    validation_rankings = validation_rankings_by_profile[selected_profile_name]
    validation_metrics, validation_per_batch = evaluate_rankings(
        validation_rankings,
        inputs["labels_batches"],
        top_k,
    )
    test_rankings = _rank_batches_for_profile(
        test_batches,
        "test",
        selected_profile,
        inputs,
        actor_risk_history,
        embeddings,
        include_truth=True,
    )
    test_metrics, test_per_batch = evaluate_rankings(
        test_rankings,
        inputs["labels_batches"],
        top_k,
    )
    random_baseline = compute_expected_random_baseline(test_per_batch, top_k)
    improvement = _improvement_over_random(test_metrics, random_baseline, top_k)

    ranked_operational: dict[str, pd.DataFrame] = {}
    for batch_id in inputs["batch_risk_scores"].loc[
        inputs["batch_risk_scores"]["gnn_prediction"] == 1,
        "batch_id",
    ]:
        ranking = _rank_one_batch(
            str(batch_id),
            str(inputs["batch_risk_scores"].set_index("batch_id").loc[batch_id, "split"]),
            selected_profile,
            inputs,
            actor_risk_history,
            embeddings,
            include_truth=False,
        )
        ranked_operational[str(batch_id)] = ranking
    suspects = build_operational_suspects(inputs["batch_risk_scores"], ranked_operational)

    outputs = _output_paths(config)
    for path in outputs.values():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    all_rankings = pd.concat([validation_rankings, test_rankings], ignore_index=True)
    per_batch = pd.concat([validation_per_batch, test_per_batch], ignore_index=True)
    all_rankings.to_csv(outputs["rankings"], index=False)
    per_batch.to_csv(outputs["per_batch"], index=False)
    suspects.to_csv(outputs["operational_suspects"], index=False)
    validation_results.to_csv(outputs["validation_profiles"], index=False)
    _write_localization_markdown(
        Path(outputs["markdown"]),
        selected_profile,
        validation_results,
        validation_metrics,
        test_metrics,
        random_baseline,
        improvement,
        test_rankings,
        test_per_batch,
    )
    _create_localization_figure(
        test_metrics,
        random_baseline,
        int(test_metrics["evaluated_batch_count"]),
        Path(outputs["figure"]),
    )
    payload = {
        "project": config["project"]["name"],
        "task": "counterfeit_source_localization",
        "protocol": "validation_profile_selection_then_fixed_test_evaluation",
        "seed": int(config["project"]["seed"]),
        "candidate_roles": list(localization_config["candidate_roles"]),
        "selected_profile": _jsonable(selected_profile),
        "validation_profile_summary": validation_results.to_dict("records"),
        "validation_metrics": _jsonable(validation_metrics),
        "test_metrics": _jsonable(test_metrics),
        "random_expected_baseline": _jsonable(random_baseline),
        "improvement_over_random": _jsonable(improvement),
        "quality_checks": {
            "true_source_not_used_for_candidate_generation": True,
            "true_source_not_used_for_scoring": True,
            "test_used_for_profile_selection": False,
            "attack_manifest_read": False,
            "labels_nodes_read": False,
            "labels_edges_read": False,
            "operational_output_contains_ground_truth": False,
        },
        "limitations": LIMITATIONS,
    }
    Path(outputs["json"]).write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "payload": payload,
        "validation_profiles": validation_results,
        "validation_per_batch": validation_per_batch,
        "test_per_batch": test_per_batch,
        "rankings": all_rankings,
        "operational_suspects": suspects,
        "outputs": outputs,
    }


def main() -> None:
    """CLI entry point for Day 11 source localization."""
    config = load_config()
    result = run_localization(config)
    payload = result["payload"]
    test_metrics = payload["test_metrics"]
    random_metrics = payload["random_expected_baseline"]
    improvement = payload["improvement_over_random"]

    print("Source localization complete.")
    print(
        "Validation counterfeit batch count: "
        f"{int(payload['validation_metrics']['evaluated_batch_count'])}"
    )
    print(f"Test counterfeit batch count: {int(test_metrics['evaluated_batch_count'])}")
    print(f"Selected profile: {payload['selected_profile']['name']}")
    print(f"Candidate coverage: {test_metrics['candidate_coverage']:.4f}")
    print(
        "Test Top-k/MRR: "
        f"Top-1={test_metrics['top1_accuracy']:.4f}, "
        f"Top-3={test_metrics['top3_accuracy']:.4f}, "
        f"Top-5={test_metrics['top5_accuracy']:.4f}, "
        f"MRR={test_metrics['mean_reciprocal_rank']:.4f}"
    )
    print(
        "Expected random: "
        f"Top-1={random_metrics['random_top1_accuracy']:.4f}, "
        f"Top-3={random_metrics['random_top3_accuracy']:.4f}, "
        f"Top-5={random_metrics['random_top5_accuracy']:.4f}, "
        f"MRR={random_metrics['random_mrr']:.4f}"
    )
    print(f"Improvement over random: {improvement}")
    print(f"Average candidate count: {test_metrics['mean_candidate_count']:.2f}")
    example = _example_ranking(result["rankings"])
    print("Example ranking:")
    print(example.to_string(index=False))
    print(f"Operational flagged batches with suspect rankings: {result['operational_suspects']['batch_id'].nunique()}")
    print(f"Output paths: {result['outputs']}")
    print("Test used for profile selection: False")
    print("attack_manifest.csv read: False")
    print("Operational ground-truth leakage: False")


def _rank_batches_for_profile(
    batch_ids: list[str],
    split: str,
    profile: dict[str, Any],
    inputs: dict[str, Any],
    actor_risk_history: pd.DataFrame,
    embeddings: torch.Tensor,
    include_truth: bool,
) -> pd.DataFrame:
    rankings = [
        _rank_one_batch(
            batch_id,
            split,
            profile,
            inputs,
            actor_risk_history,
            embeddings,
            include_truth,
        )
        for batch_id in batch_ids
    ]
    non_empty = [ranking for ranking in rankings if not ranking.empty]
    if not non_empty:
        return pd.DataFrame()
    return pd.concat(non_empty, ignore_index=True)


def _rank_one_batch(
    batch_id: str,
    split: str,
    profile: dict[str, Any],
    inputs: dict[str, Any],
    actor_risk_history: pd.DataFrame,
    embeddings: torch.Tensor,
    include_truth: bool,
) -> pd.DataFrame:
    candidates = build_candidate_set(
        batch_id,
        inputs["events"],
        inputs["nodes"],
        inputs["supply_edges"],
        {
            "localization": {
                "candidate_roles": _runtime_config(inputs)["localization"]["candidate_roles"],
                **_candidate_config(inputs),
            }
        },
    )
    features = compute_candidate_features(
        batch_id,
        candidates,
        inputs["events"],
        inputs["violations"],
        actor_risk_history,
        inputs["entity_index"],
        embeddings,
        _runtime_config(inputs),
    )
    ranked = rank_candidates(features, profile)
    if ranked.empty:
        return ranked
    ranked.insert(0, "split", split)
    if include_truth:
        label = inputs["labels_batches"].set_index("batch_id").loc[batch_id]
        true_source = str(label["true_source_node_id"])
        ranked["true_source_node_id"] = true_source
        ranked["is_true_source"] = ranked["candidate_node_id"] == true_source
    else:
        ranked["true_source_node_id"] = ""
        ranked["is_true_source"] = False
    return ranked[
        [
            "split",
            "batch_id",
            "rank",
            "candidate_node_id",
            "candidate_role",
            "on_path",
            "first_path_index",
            "path_connection_count",
            "embedding_similarity",
            "actor_risk",
            "actor_risk_normalized",
            "violation_signal",
            "violation_signal_normalized",
            "path_proximity",
            "path_proximity_normalized",
            "final_score",
            "selected_profile",
            "true_source_node_id",
            "is_true_source",
        ]
    ]


def _candidate_config(inputs: dict[str, Any]) -> dict[str, Any]:
    return inputs.get(
        "_candidate_config",
        {
            "nearby_candidate_limit": 12,
            "minimum_candidate_count": 5,
        },
    )


def _runtime_config(inputs: dict[str, Any]) -> dict[str, Any]:
    return inputs.get(
        "_config",
        {
            "localization": {
                "candidate_roles": ["distributor", "warehouse"],
                "severity_weights": {
                    "high": 1.0,
                    "medium": 0.6,
                    "low": 0.3,
                    "unknown": 0.4,
                }
            }
        },
    )


def _counterfeit_batches(labels_with_splits: pd.DataFrame, split: str) -> list[str]:
    rows = labels_with_splits.loc[
        (labels_with_splits["split"] == split)
        & (labels_with_splits["batch_authenticity"] == "counterfeit")
    ]
    return rows.sort_values("batch_id")["batch_id"].astype(str).tolist()


def _output_paths(config: dict[str, Any]) -> dict[str, str]:
    return {
        key: str(Path(value))
        for key, value in config["localization"]["outputs"].items()
    }


def _aggregate_per_batch(per_batch: pd.DataFrame, top_k: list[int]) -> dict[str, Any]:
    if per_batch.empty:
        return {
            "evaluated_batch_count": 0,
            "candidate_coverage": 0.0,
            "top1_accuracy": 0.0,
            "top3_accuracy": 0.0,
            "top5_accuracy": 0.0,
            "mean_reciprocal_rank": 0.0,
            "mean_true_source_rank": 0.0,
            "median_true_source_rank": 0.0,
            "mean_candidate_count": 0.0,
            "minimum_candidate_count": 0,
            "maximum_candidate_count": 0,
        }
    count = len(per_batch)
    ranks = pd.to_numeric(per_batch["true_source_rank"], errors="coerce").dropna()
    metrics = {
        "evaluated_batch_count": int(count),
        "candidate_coverage": float(per_batch["candidate_covered"].mean()),
        "mean_reciprocal_rank": float(per_batch["reciprocal_rank"].mean()),
        "mean_true_source_rank": float(ranks.mean()) if not ranks.empty else 0.0,
        "median_true_source_rank": float(ranks.median()) if not ranks.empty else 0.0,
        "mean_candidate_count": float(per_batch["candidate_count"].mean()),
        "minimum_candidate_count": int(per_batch["candidate_count"].min()),
        "maximum_candidate_count": int(per_batch["candidate_count"].max()),
    }
    for k in top_k:
        metrics[f"top{k}_accuracy"] = float(per_batch[f"top{k}_hit"].mean())
    return metrics


def _embedding_tensor(embeddings: torch.Tensor | dict[str, Any]) -> torch.Tensor:
    tensor = embeddings["embeddings"] if isinstance(embeddings, dict) else embeddings
    return tensor.detach().cpu().float()


def _entity_graph_index_lookup(entity_index_df: pd.DataFrame) -> dict[str, int]:
    if entity_index_df["entity_id"].duplicated().any():
        raise ValueError("entity_index contains duplicate entity_id values.")
    return {
        str(row["entity_id"]): int(row["graph_index"])
        for row in entity_index_df.to_dict("records")
    }


def _embedding_for_entity(
    entity_id: str,
    entity_lookup: dict[str, int],
    embeddings: torch.Tensor,
) -> torch.Tensor:
    if entity_id not in entity_lookup:
        raise ValueError(f"Entity missing from entity_index: {entity_id}")
    return embeddings[int(entity_lookup[entity_id])]


def _cosine_similarity_01(left: torch.Tensor, right: torch.Tensor) -> float:
    denominator = float(torch.linalg.norm(left).item() * torch.linalg.norm(right).item())
    if denominator <= 1e-12:
        return 0.5
    cosine = float(torch.dot(left, right).item() / denominator)
    return float(np.clip((cosine + 1.0) / 2.0, 0.0, 1.0))


def _candidate_violation_signal(
    candidate_id: str,
    batch_violations: pd.DataFrame,
    event_node_lookup: dict[str, str],
    severity_weights: dict[str, Any],
) -> float:
    total = 0.0
    for violation in batch_violations.to_dict("records"):
        involved = {str(violation.get("node_id", ""))}
        for field in ["event_id", "related_event_id"]:
            event_id = str(violation.get(field, "") or "")
            if event_id in event_node_lookup:
                involved.add(event_node_lookup[event_id])
        if candidate_id in involved:
            severity = str(violation.get("severity", "unknown")).lower()
            total += float(severity_weights.get(severity, severity_weights.get("unknown", 0.4)))
    return total


def _anchor_path_index(
    batch_id: str,
    path: list[str],
    events_df: pd.DataFrame,
    violations_df: pd.DataFrame,
) -> int:
    if not path:
        return 0
    path_index = {node_id: index for index, node_id in enumerate(path)}
    batch_events = events_df.loc[events_df["batch_id"] == batch_id].copy()
    batch_events["timestamp"] = pd.to_datetime(batch_events["timestamp"], errors="coerce")
    event_lookup = batch_events.set_index("event_id").to_dict("index")
    violation_events: list[tuple[pd.Timestamp, str]] = []
    for violation in violations_df.loc[violations_df["batch_id"] == batch_id].to_dict("records"):
        for field in ["event_id", "related_event_id"]:
            event_id = str(violation.get(field, "") or "")
            if event_id in event_lookup:
                event = event_lookup[event_id]
                node_id = str(event["node_id"])
                if node_id in path_index:
                    violation_events.append((event["timestamp"], node_id))
    if violation_events:
        _, node_id = sorted(violation_events, key=lambda item: item[0])[0]
        return int(path_index[node_id])
    eligible = batch_events.loc[
        batch_events["event_type"].isin(["received", "inspected"])
        & batch_events["node_id"].isin(path)
    ].sort_values("timestamp")
    for node_id in eligible["node_id"].astype(str):
        if node_id in path_index and node_id[0] in {"D", "W"}:
            return int(path_index[node_id])
    for node_id in path:
        if node_id[0] in {"D", "W"}:
            return int(path_index[node_id])
    return 0


def _path_proximity(candidate_index: int, anchor_index: int) -> float:
    if candidate_index <= anchor_index:
        return float(1.0 / (1 + anchor_index - candidate_index))
    return float(0.25 / (1 + candidate_index - anchor_index))


def _minmax_or_half(values: pd.Series) -> pd.Series:
    minimum = float(values.min())
    maximum = float(values.max())
    if abs(maximum - minimum) < 1e-12:
        return pd.Series([0.5] * len(values), index=values.index, dtype=float)
    return (values.astype(float) - minimum) / (maximum - minimum)


def _validate_profile(profile: dict[str, Any]) -> None:
    weights = [float(profile[feature]) for feature in PROFILE_FEATURES]
    if any(weight < 0.0 for weight in weights) or abs(sum(weights) - 1.0) > 1e-8:
        raise ValueError(f"Invalid scoring profile weights: {profile.get('name')}")


def _harmonic_number(n: int) -> float:
    return float(sum(1.0 / index for index in range(1, int(n) + 1)))


def _improvement_over_random(
    test_metrics: dict[str, Any],
    random_baseline: dict[str, float],
    top_k: list[int],
) -> dict[str, float]:
    result = {
        f"localizer_minus_random_top{k}": float(
            test_metrics[f"top{k}_accuracy"] - random_baseline[f"random_top{k}_accuracy"]
        )
        for k in top_k
    }
    result["localizer_minus_random_mrr"] = float(
        test_metrics["mean_reciprocal_rank"] - random_baseline["random_mrr"]
    )
    return result


def _evidence_summary(candidate: dict[str, Any]) -> str:
    pieces = ["On batch path" if float(candidate["on_path"]) == 1.0 else "Upstream of batch path"]
    if float(candidate["embedding_similarity"]) >= 0.75:
        pieces.append("high embedding similarity")
    elif float(candidate["embedding_similarity"]) >= 0.55:
        pieces.append("moderate embedding similarity")
    violation_signal = float(candidate["violation_signal"])
    if violation_signal > 0:
        pieces.append(f"{violation_signal:.1f} weighted custody-violation signal")
    else:
        pieces.append("no linked custody violations")
    return "; ".join(pieces) + "."


def _write_localization_markdown(
    output_path: Path,
    selected_profile: dict[str, Any],
    validation_profiles: pd.DataFrame,
    validation_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    random_baseline: dict[str, float],
    improvement: dict[str, float],
    test_rankings: pd.DataFrame,
    test_per_batch: pd.DataFrame,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    test_count = int(test_metrics["evaluated_batch_count"])
    table = pd.DataFrame(
        [
            {
                "Method": "Proposed Localizer",
                "Candidate Coverage": test_metrics["candidate_coverage"],
                "Top-1": test_metrics["top1_accuracy"],
                "Top-3": test_metrics["top3_accuracy"],
                "Top-5": test_metrics["top5_accuracy"],
                "MRR": test_metrics["mean_reciprocal_rank"],
            },
            {
                "Method": "Expected Random Ranking",
                "Candidate Coverage": 1.0,
                "Top-1": random_baseline["random_top1_accuracy"],
                "Top-3": random_baseline["random_top3_accuracy"],
                "Top-5": random_baseline["random_top5_accuracy"],
                "MRR": random_baseline["random_mrr"],
            },
        ]
    )
    example = _example_ranking(test_rankings)
    example_batch = str(example["batch_id"].iloc[0]) if not example.empty else ""
    source_rank = (
        test_per_batch.set_index("batch_id").loc[example_batch, "true_source_rank"]
        if example_batch
        else ""
    )
    lines = [
        "# PharmaGraph-Integrity Source Localization",
        "",
        "## Protocol",
        "",
        "- Candidate generation used event paths and supply topology without source labels.",
        "- Scoring-profile selection used counterfeit validation batches only.",
        "- The selected profile was frozen before fixed test evaluation.",
        f"- Test counterfeit count: {test_count}.",
        "- Candidate roles: distributor and warehouse.",
        "",
        "## Selected Scoring Profile",
        "",
        f"`{selected_profile['name']}` with weights: "
        + ", ".join(f"{feature}={selected_profile[feature]}" for feature in PROFILE_FEATURES),
        "",
        "## Validation Results",
        "",
        _markdown_table(validation_profiles),
        "",
        "## Test Results",
        "",
        _markdown_table(table),
        "",
        "## Improvement Over Random",
        "",
        _markdown_table(pd.DataFrame([improvement])),
        "",
        "## Example Ranked Investigation",
        "",
        f"Batch ID: `{example_batch}`",
        "",
        _markdown_table(
            example[
                [
                    "rank",
                    "candidate_node_id",
                    "candidate_role",
                    "final_score",
                    "is_true_source",
                ]
            ].head(5)
        ),
        "",
        f"True source rank: {source_rank}",
        "",
        "## Limitations",
        "",
    ]
    lines.extend([f"- {limitation}." for limitation in LIMITATIONS])
    lines.extend(
        [
            "",
            "The method ranks plausible source candidates. It does not prove which node committed fraud.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _create_localization_figure(
    test_metrics: dict[str, Any],
    random_baseline: dict[str, float],
    evaluated_count: int,
    output_path: Path,
) -> Path:
    metrics = ["Top-1", "Top-3", "Top-5", "MRR"]
    localizer_values = [
        test_metrics["top1_accuracy"],
        test_metrics["top3_accuracy"],
        test_metrics["top5_accuracy"],
        test_metrics["mean_reciprocal_rank"],
    ]
    random_values = [
        random_baseline["random_top1_accuracy"],
        random_baseline["random_top3_accuracy"],
        random_baseline["random_top5_accuracy"],
        random_baseline["random_mrr"],
    ]
    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, localizer_values, width, label="Proposed Localizer")
    ax.bar(x + width / 2, random_values, width, label="Expected Random Ranking")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(f"Source Localization Top-k Accuracy (n={evaluated_count})")
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def _example_ranking(rankings: pd.DataFrame) -> pd.DataFrame:
    if rankings.empty:
        return rankings
    covered_batches = (
        rankings.loc[rankings["is_true_source"]]
        .sort_values(["split", "batch_id", "rank"])["batch_id"]
        .astype(str)
        .tolist()
    )
    batch_id = covered_batches[0] if covered_batches else str(rankings["batch_id"].iloc[0])
    return rankings.loc[rankings["batch_id"] == batch_id].sort_values("rank").head(5)


def _markdown_table(dataframe: pd.DataFrame) -> str:
    if dataframe.empty:
        return "_No rows._"
    columns = list(dataframe.columns)
    rows = [
        "| " + " | ".join(str(column) for column in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in dataframe.iterrows():
        rows.append(
            "| "
            + " | ".join(_format_value(row[column]) for column in columns)
            + " |"
        )
    return "\n".join(rows)


def _format_value(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def _require_columns(dataframe: pd.DataFrame, name: str, columns: Iterable[str]) -> None:
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


if __name__ == "__main__":
    main()
