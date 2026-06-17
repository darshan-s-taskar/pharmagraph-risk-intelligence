"""Command-line entry point for synthetic data generation."""

from __future__ import annotations

from pathlib import Path

from src.config import load_config
from src.generator.attacks import inject_attacks, save_attack_outputs
from src.generator.journeys import generate_batches, generate_events
from src.generator.topology import generate_topology, save_topology


def run_pipeline(config: dict) -> dict[str, object]:
    """Run the full synthetic data generator from clean data to attacked outputs."""
    nodes_df, edges_df = generate_topology(config)
    save_topology(nodes_df, edges_df, config)
    clean_batches_df = generate_batches(nodes_df, config)
    clean_events_df = generate_events(clean_batches_df, nodes_df, edges_df, config)
    (
        attacked_batches_df,
        attacked_events_df,
        labels_nodes_df,
        labels_batches_df,
        labels_edges_df,
        attack_manifest_df,
    ) = inject_attacks(
        nodes_df,
        edges_df,
        clean_batches_df,
        clean_events_df,
        config,
    )
    save_attack_outputs(
        attacked_batches_df,
        attacked_events_df,
        labels_nodes_df,
        labels_batches_df,
        labels_edges_df,
        attack_manifest_df,
        config,
    )

    return {
        "nodes": nodes_df,
        "edges": edges_df,
        "batches": attacked_batches_df,
        "events": attacked_events_df,
        "labels_nodes": labels_nodes_df,
        "labels_batches": labels_batches_df,
        "labels_edges": labels_edges_df,
        "attack_manifest": attack_manifest_df,
    }


def main() -> None:
    """Generate and save the Day 5 synthetic attacked dataset."""
    config = load_config()
    outputs = run_pipeline(config)
    nodes_df = outputs["nodes"]
    edges_df = outputs["edges"]
    batches_df = outputs["batches"]
    events_df = outputs["events"]
    labels_nodes_df = outputs["labels_nodes"]
    labels_batches_df = outputs["labels_batches"]
    attack_manifest_df = outputs["attack_manifest"]

    data_dir = Path(config["paths"]["data_dir"])
    manifest_counts = attack_manifest_df["attack_type"].value_counts()
    genuine_count = int((labels_batches_df["batch_authenticity"] == "genuine").sum())
    counterfeit_count = int(
        (labels_batches_df["batch_authenticity"] == "counterfeit").sum()
    )
    compromised_node_count = int(labels_nodes_df["node_risk_label"].sum())

    print("Synthetic attacked dataset generated.")
    print(f"Nodes: {len(nodes_df)}")
    print(f"Edges: {len(edges_df)}")
    print(f"Batches: {len(batches_df)}")
    print(f"Events: {len(events_df)}")
    print(f"Compromised node count: {compromised_node_count}")
    print(f"Genuine batch count: {genuine_count}")
    print(f"Counterfeit batch count: {counterfeit_count}")
    print(f"Duplicate-scan count: {int(manifest_counts.get('duplicate_scan', 0))}")
    print(f"Custody-break count: {int(manifest_counts.get('custody_break', 0))}")
    print(f"Route-deviation count: {int(manifest_counts.get('route_deviation', 0))}")
    print(f"Collusion count: {int(manifest_counts.get('collusion', 0))}")
    print(f"Benign-noise count: {int(manifest_counts.get('benign_noise', 0))}")
    print(f"Nodes file: {data_dir / 'nodes.csv'}")
    print(f"Edges file: {data_dir / 'supply_edges.csv'}")
    print(f"Batches file: {data_dir / 'batches.csv'}")
    print(f"Events file: {data_dir / 'events.csv'}")
    print(f"Node labels file: {data_dir / 'labels_nodes.csv'}")
    print(f"Batch labels file: {data_dir / 'labels_batches.csv'}")
    print(f"Edge labels file: {data_dir / 'labels_edges.csv'}")
    print(f"Attack manifest file: {data_dir / 'attack_manifest.csv'}")


if __name__ == "__main__":
    main()
