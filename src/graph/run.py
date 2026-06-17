"""CLI for building graph tensors and fair tabular features."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config
from src.graph.builder import (
    build_actor_features,
    build_batch_features,
    build_graph,
    create_batch_splits,
    save_graph_outputs,
    validate_no_label_leakage,
)
from src.ledger.ledger import EventLedger


def main() -> None:
    """Build graph and tabular artifacts from operational data."""
    config = load_config()
    data_dir = Path(config["paths"]["data_dir"])
    required_paths = {
        "nodes": data_dir / "nodes.csv",
        "supply_edges": data_dir / "supply_edges.csv",
        "batches": data_dir / "batches.csv",
        "violations": data_dir / "violations.csv",
        "labels_nodes": data_dir / "labels_nodes.csv",
        "labels_batches": data_dir / "labels_batches.csv",
        "labels_edges": data_dir / "labels_edges.csv",
        "ledger": Path(config["ledger"]["sqlite_path"]),
    }
    for name, path in required_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required {name} input not found: {path}")

    ledger = EventLedger(
        config["ledger"]["sqlite_path"],
        genesis_hash=config["ledger"]["genesis_hash"],
    )
    chain_valid = ledger.verify_chain()
    if not chain_valid:
        raise RuntimeError("Ledger hash-chain verification failed.")
    events_df = ledger.get_all_events()

    nodes_df = pd.read_csv(required_paths["nodes"])
    supply_edges_df = pd.read_csv(required_paths["supply_edges"])
    batches_df = pd.read_csv(required_paths["batches"])
    violations_df = pd.read_csv(required_paths["violations"])
    labels_nodes_df = pd.read_csv(required_paths["labels_nodes"])
    labels_batches_df = pd.read_csv(required_paths["labels_batches"])
    labels_edges_df = pd.read_csv(required_paths["labels_edges"])

    actor_features_df = build_actor_features(
        nodes_df,
        supply_edges_df,
        events_df,
        violations_df,
        config,
    )
    batch_features_df = build_batch_features(
        batches_df,
        events_df,
        nodes_df,
        supply_edges_df,
        violations_df,
        config,
    )
    validate_no_label_leakage(
        batch_features_df,
        [column for column in actor_features_df.columns if column != "entity_id"],
        [],
    )
    splits_df = create_batch_splits(labels_batches_df, config)
    graph_data, entity_index_df, metadata = build_graph(
        nodes_df,
        supply_edges_df,
        batches_df,
        events_df,
        violations_df,
        labels_nodes_df,
        labels_batches_df,
        labels_edges_df,
        splits_df,
        config,
    )
    save_graph_outputs(
        graph_data,
        entity_index_df,
        batch_features_df,
        splits_df,
        metadata,
        config,
    )

    labels_by_batch = labels_batches_df.set_index("batch_id")["batch_authenticity"]
    split_summary = {}
    for split_name, group in splits_df.groupby("split"):
        split_summary[split_name] = {
            "count": int(len(group)),
            "positive": int((labels_by_batch.loc[group["batch_id"]] == "counterfeit").sum()),
        }

    graph_config = config["graph"]
    print("Graph build complete.")
    print(f"Chain valid: {chain_valid}")
    print(f"Actor node count: {int(graph_data.actor_mask.sum())}")
    print(f"Batch node count: {int(graph_data.batch_mask.sum())}")
    print(f"Total graph node count: {graph_data.num_nodes}")
    print(f"Total graph edge count: {graph_data.edge_index.shape[1]}")
    print(f"Node feature dimension: {graph_data.x.shape[1]}")
    print(f"Batch feature dimension: {len(batch_features_df.columns) - 1}")
    for split_name in ["train", "val", "test"]:
        values = split_summary.get(split_name, {"count": 0, "positive": 0})
        print(
            f"{split_name} count: {values['count']} "
            f"positive count: {values['positive']}"
        )
    print(f"Graph path: {graph_config['graph_path']}")
    print(f"Entity index path: {graph_config['entity_index_path']}")
    print(f"Batch features path: {graph_config['batch_features_path']}")
    print(f"Splits path: {graph_config['splits_path']}")
    print(f"Metadata path: {graph_config['metadata_path']}")
    print("Leakage check passed: True")
    print("attack_manifest.csv read: False")


if __name__ == "__main__":
    main()
