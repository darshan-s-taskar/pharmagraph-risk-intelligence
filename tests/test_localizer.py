"""Tests for Day 11 counterfeit source localization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.localization.localizer import (
    build_actor_risk_scores,
    build_batch_path,
    build_candidate_set,
    build_operational_suspects,
    compute_candidate_features,
    compute_expected_random_baseline,
    evaluate_rankings,
    rank_candidates,
    run_localization,
    select_profile,
    validate_scoring_profiles,
)


def _config(tmp_path: Path | None = None) -> dict:
    outputs = {
        "json": "results/localization.json",
        "markdown": "results/localization.md",
        "validation_profiles": "results/localization_validation_profiles.csv",
        "per_batch": "results/localization_per_batch.csv",
        "rankings": "results/localization_rankings.csv",
        "operational_suspects": "data/source_suspects.csv",
        "figure": "results/figures/source_localization_topk.png",
    }
    if tmp_path is not None:
        outputs = {
            "json": str(tmp_path / "results" / "localization.json"),
            "markdown": str(tmp_path / "results" / "localization.md"),
            "validation_profiles": str(tmp_path / "results" / "profiles.csv"),
            "per_batch": str(tmp_path / "results" / "per_batch.csv"),
            "rankings": str(tmp_path / "results" / "rankings.csv"),
            "operational_suspects": str(tmp_path / "data" / "source_suspects.csv"),
            "figure": str(tmp_path / "results" / "figures" / "topk.png"),
        }
    return {
        "project": {"name": "PharmaGraph-Integrity", "seed": 7},
        "paths": {
            "data_dir": str(tmp_path / "data") if tmp_path else "data",
            "results_dir": str(tmp_path / "results") if tmp_path else "results",
        },
        "localization": {
            "candidate_roles": ["distributor", "warehouse"],
            "nearby_candidate_limit": 2,
            "minimum_candidate_count": 5,
            "top_k": [1, 3, 5],
            "actor_risk_reference_splits": ["train"],
            "severity_weights": {"high": 1.0, "medium": 0.6, "low": 0.3, "unknown": 0.4},
            "scoring_profiles": [
                {
                    "name": "balanced",
                    "embedding_similarity": 0.30,
                    "actor_risk": 0.25,
                    "violation_signal": 0.20,
                    "path_proximity": 0.15,
                    "on_path": 0.10,
                },
                {
                    "name": "relational",
                    "embedding_similarity": 0.40,
                    "actor_risk": 0.35,
                    "violation_signal": 0.10,
                    "path_proximity": 0.10,
                    "on_path": 0.05,
                },
            ],
            "profile_selection": {
                "primary_metric": "top3_accuracy",
                "tie_breakers": ["mrr", "top1_accuracy"],
            },
            "outputs": outputs,
        },
    }


def _nodes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "node_id": ["M1", "D1", "D2", "D3", "W1", "W2", "P1"],
            "role": [
                "manufacturer",
                "distributor",
                "distributor",
                "distributor",
                "warehouse",
                "warehouse",
                "pharmacy",
            ],
        }
    )


def _edges() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source": ["M1", "M1", "D1", "D2", "D3", "W1", "W2", "D1"],
            "target": ["D1", "D2", "W1", "W1", "W1", "P1", "P1", "P1"],
            "source_role": [
                "manufacturer",
                "manufacturer",
                "distributor",
                "distributor",
                "distributor",
                "warehouse",
                "warehouse",
                "distributor",
            ],
            "target_role": [
                "distributor",
                "distributor",
                "warehouse",
                "warehouse",
                "warehouse",
                "pharmacy",
                "pharmacy",
                "pharmacy",
            ],
        }
    )


def _events() -> pd.DataFrame:
    rows = []
    event_id = 1
    specs = {
        "B1": ["M1", "D1", "D1", "W1", "W1", "P1"],
        "B2": ["M1", "D2", "D2", "W1", "W1", "P1"],
        "B3": ["M1", "D1", "D1", "W1", "W1", "P1"],
        "B4": ["M1", "D3", "D3", "W1", "W1", "P1"],
    }
    types = ["manufactured", "dispatched", "received", "dispatched", "received", "dispensed"]
    for batch_id, nodes in specs.items():
        for idx, node_id in enumerate(nodes):
            rows.append(
                {
                    "event_id": f"E{event_id}",
                    "batch_id": batch_id,
                    "event_type": types[idx],
                    "timestamp": f"2025-01-0{idx + 1} 00:00:00",
                    "node_id": node_id,
                    "related_node_id": "",
                }
            )
            event_id += 1
    return pd.DataFrame(rows)


def _risk_scores() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "batch_id": ["B1", "B2", "B3", "B4"],
            "graph_index": [7, 8, 9, 10],
            "split": ["val", "test", "train", "train"],
            "gnn_risk_score": [0.9, 0.8, 0.2, 0.6],
            "gnn_prediction": [1, 1, 0, 0],
        }
    )


def _labels() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "batch_id": ["B1", "B2", "B3", "B4"],
            "batch_authenticity": ["counterfeit", "counterfeit", "genuine", "genuine"],
            "true_source_node_id": ["D1", "D2", "", ""],
            "attack_types": ["source_injection", "source_injection", "", ""],
        }
    )


def _splits() -> pd.DataFrame:
    return pd.DataFrame({"batch_id": ["B1", "B2", "B3", "B4"], "split": ["val", "test", "train", "train"]})


def _violations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "batch_id": ["B1", "B1", "B2"],
            "node_id": ["D1", "W1", "D2"],
            "severity": ["high", "medium", "low"],
            "event_id": ["E3", "E5", "E9"],
            "related_event_id": ["", "E4", ""],
        }
    )


def _entity_index() -> pd.DataFrame:
    ids = ["M1", "D1", "D2", "D3", "W1", "W2", "P1", "B1", "B2", "B3", "B4"]
    types = ["actor"] * 7 + ["batch"] * 4
    return pd.DataFrame({"graph_index": range(len(ids)), "entity_id": ids, "entity_type": types})


def _embeddings() -> dict:
    tensor = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.5],
            [1.0, 1.0],
            [0.2, 0.8],
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.4, 0.4],
            [0.3, 0.7],
        ],
        dtype=torch.float32,
    )
    return {"embeddings": tensor, "entity_count": len(tensor), "embedding_dim": 2, "seed": 7}


def _write_inputs(tmp_path: Path) -> dict:
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    _events().to_csv(data_dir / "events.csv", index=False)
    _nodes().to_csv(data_dir / "nodes.csv", index=False)
    _edges().to_csv(data_dir / "supply_edges.csv", index=False)
    _violations().to_csv(data_dir / "violations.csv", index=False)
    _entity_index().to_csv(data_dir / "entity_index.csv", index=False)
    torch.save(_embeddings(), data_dir / "entity_embeddings.pt")
    _risk_scores().to_csv(data_dir / "batch_risk_scores.csv", index=False)
    _splits().to_csv(data_dir / "batch_splits.csv", index=False)
    _labels().to_csv(data_dir / "labels_batches.csv", index=False)
    (results_dir / "gnn_sage.json").write_text(json.dumps({"attack_manifest_read": False}))
    return _config(tmp_path)


def test_batch_path_is_chronological_unique() -> None:
    events = pd.DataFrame(
        {
            "event_id": ["E2", "E1", "E3"],
            "timestamp": ["2025-01-02", "2025-01-01", "2025-01-03"],
            "node_id": ["D1", "M1", "D1"],
        }
    )
    assert build_batch_path(events) == ["M1", "D1"]


def test_candidate_set_roles_uniqueness_upstream_and_limit() -> None:
    candidates = build_candidate_set("B1", _events(), _nodes(), _edges(), _config())
    ids = set(candidates["candidate_node_id"])

    assert {"D1", "W1"}.issubset(ids)
    assert "M1" not in ids
    assert "P1" not in ids
    assert candidates["candidate_node_id"].is_unique
    assert "D2" in ids or "D3" in ids
    assert len(candidates) >= _config()["localization"]["minimum_candidate_count"]


def test_candidate_creation_does_not_require_true_source() -> None:
    candidates = build_candidate_set("B1", _events(), _nodes(), _edges(), _config())
    assert "true_source_node_id" not in candidates.columns


def test_embedding_similarity_and_feature_ranges() -> None:
    actor_history = build_actor_risk_scores(_events(), _risk_scores(), ["train"])
    candidates = build_candidate_set("B1", _events(), _nodes(), _edges(), _config())
    features = compute_candidate_features(
        "B1",
        candidates,
        _events(),
        _violations(),
        actor_history,
        _entity_index(),
        _embeddings(),
        _config(),
    )
    d1 = features.loc[features["candidate_node_id"] == "D1"].iloc[0]

    assert d1["embedding_similarity"] == pytest.approx(1.0)
    assert features["embedding_similarity"].between(0, 1).all()
    assert np.isfinite(features.select_dtypes(include=[np.number]).to_numpy()).all()


def test_actor_risk_uses_reference_splits_and_excludes_target_batch() -> None:
    history = build_actor_risk_scores(_events(), _risk_scores(), ["train"])
    assert set(history["batch_id"]) == {"B3", "B4"}

    candidates = pd.DataFrame(
        {
            "batch_id": ["B3"],
            "candidate_node_id": ["D1"],
            "candidate_role": ["distributor"],
            "on_path": [1.0],
            "first_path_index": [1],
            "path_connection_count": [1.0],
        }
    )
    features = compute_candidate_features(
        "B3",
        candidates,
        _events(),
        _violations(),
        history,
        _entity_index(),
        _embeddings(),
        _config(),
    )
    assert features.iloc[0]["actor_risk"] == pytest.approx(history["gnn_risk_score"].median())


def test_violation_signal_event_mapping_and_path_proximity() -> None:
    history = build_actor_risk_scores(_events(), _risk_scores(), ["train"])
    candidates = build_candidate_set("B1", _events(), _nodes(), _edges(), _config())
    features = compute_candidate_features(
        "B1",
        candidates,
        _events(),
        _violations(),
        history,
        _entity_index(),
        _embeddings(),
        _config(),
    )
    d1 = features.loc[features["candidate_node_id"] == "D1"].iloc[0]
    w1 = features.loc[features["candidate_node_id"] == "W1"].iloc[0]
    nearby = features.loc[features["on_path"] == 0].iloc[0]

    assert d1["violation_signal"] == pytest.approx(1.0)
    assert w1["violation_signal"] == pytest.approx(0.6)
    assert d1["path_proximity"] > w1["path_proximity"]
    assert nearby["path_proximity"] == 0.0


def test_constant_normalization_and_profile_validation() -> None:
    bad_config = _config()
    bad_config["localization"]["scoring_profiles"][0]["on_path"] = 0.2
    with pytest.raises(ValueError, match="sum"):
        validate_scoring_profiles(bad_config)

    features = pd.DataFrame(
        {
            "candidate_node_id": ["D1", "D2"],
            "candidate_role": ["distributor", "distributor"],
            "on_path": [1.0, 0.0],
            "first_path_index": [1, -1],
            "path_connection_count": [1.0, 1.0],
            "embedding_similarity": [0.5, 0.6],
            "actor_risk": [0.2, 0.2],
            "actor_risk_normalized": [0.5, 0.5],
            "violation_signal": [0.0, 0.0],
            "violation_signal_normalized": [0.5, 0.5],
            "path_proximity": [0.0, 0.0],
            "path_proximity_normalized": [0.5, 0.5],
        }
    )
    ranked = rank_candidates(features, _config()["localization"]["scoring_profiles"][0])
    assert ranked["final_score"].notna().all()


def test_ranking_is_deterministic_and_does_not_need_true_source() -> None:
    history = build_actor_risk_scores(_events(), _risk_scores(), ["train"])
    features = compute_candidate_features(
        "B1",
        build_candidate_set("B1", _events(), _nodes(), _edges(), _config()),
        _events(),
        _violations(),
        history,
        _entity_index(),
        _embeddings(),
        _config(),
    )
    profile = _config()["localization"]["scoring_profiles"][0]
    first = rank_candidates(features, profile)
    second = rank_candidates(features, profile)

    assert first["candidate_node_id"].tolist() == second["candidate_node_id"].tolist()
    assert "true_source_node_id" not in first.columns


def test_evaluation_metrics_known_example_and_missing_source() -> None:
    rankings = pd.DataFrame(
        {
            "split": ["test"] * 5,
            "batch_id": ["B1", "B1", "B2", "B2", "B3"],
            "rank": [1, 2, 1, 2, 1],
            "candidate_node_id": ["D1", "D2", "D3", "D2", "D4"],
            "selected_profile": ["balanced"] * 5,
        }
    )
    labels = pd.DataFrame(
        {
            "batch_id": ["B1", "B2", "B3"],
            "true_source_node_id": ["D1", "D2", "DX"],
        }
    )
    metrics, per_batch = evaluate_rankings(rankings, labels, [1, 3, 5])

    assert metrics["top1_accuracy"] == pytest.approx(1 / 3)
    assert metrics["top3_accuracy"] == pytest.approx(2 / 3)
    assert metrics["top5_accuracy"] == pytest.approx(2 / 3)
    assert metrics["mean_reciprocal_rank"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert metrics["candidate_coverage"] == pytest.approx(2 / 3)
    assert per_batch.loc[per_batch["batch_id"] == "B3", "reciprocal_rank"].iloc[0] == 0


def test_expected_random_metrics() -> None:
    per_batch = pd.DataFrame({"candidate_count": [2, 4]})
    metrics = compute_expected_random_baseline(per_batch, [1, 3, 5])

    assert metrics["random_top1_accuracy"] == pytest.approx((1 / 2 + 1 / 4) / 2)
    assert metrics["random_top3_accuracy"] == pytest.approx((1 + 3 / 4) / 2)
    assert metrics["random_top5_accuracy"] == 1.0
    assert metrics["random_mrr"] == pytest.approx(((1 + 1 / 2) / 2 + (1 + 1 / 2 + 1 / 3 + 1 / 4) / 4) / 2)


def test_profile_selection_validation_only_and_tie_breaking() -> None:
    results = pd.DataFrame(
        {
            "profile": ["a", "b", "c"],
            "top3_accuracy": [0.8, 0.8, 0.7],
            "mrr": [0.5, 0.6, 0.9],
            "top1_accuracy": [0.9, 0.7, 1.0],
            "test_top3_accuracy": [1.0, 0.0, 1.0],
        }
    )
    assert select_profile(results) == "b"


def test_operational_suspects_exclude_ground_truth_fields() -> None:
    ranking = pd.DataFrame(
        {
            "rank": [1],
            "candidate_node_id": ["D1"],
            "candidate_role": ["distributor"],
            "final_score": [0.9],
            "on_path": [1.0],
            "embedding_similarity": [0.8],
            "actor_risk": [0.2],
            "violation_signal": [1.0],
            "path_proximity": [1.0],
        }
    )
    suspects = build_operational_suspects(_risk_scores(), {"B1": ranking})
    forbidden = {
        "true_source_node_id",
        "is_true_source",
        "batch_authenticity",
        "attack_types",
        "inspection_priority",
        "node_risk_label",
    }
    assert forbidden.isdisjoint(suspects.columns)


def test_run_localization_outputs_are_deterministic_and_no_manifest_required(tmp_path: Path) -> None:
    config = _write_inputs(tmp_path)
    first = run_localization(config)
    second = run_localization(config)

    assert first["payload"] == second["payload"]
    assert Path(first["outputs"]["json"]).exists()
    assert Path(first["outputs"]["markdown"]).exists()
    assert Path(first["outputs"]["figure"]).exists()
    assert not (Path(config["paths"]["data_dir"]) / "attack_manifest.csv").exists()
    assert not (Path(config["paths"]["data_dir"]) / "labels_nodes.csv").exists()
    assert not (Path(config["paths"]["data_dir"]) / "labels_edges.csv").exists()
    assert first["rankings"].groupby("batch_id")["is_true_source"].sum().le(1).all()
    assert not first["operational_suspects"].empty
