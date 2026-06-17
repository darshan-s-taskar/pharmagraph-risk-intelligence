"""Command-line entry point for synthetic data generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config
from src.generator.journeys import generate_events, generate_batches, save_journeys
from src.generator.topology import generate_topology, save_topology


def _load_or_generate_topology(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(config["paths"]["data_dir"])
    nodes_path = data_dir / "nodes.csv"
    edges_path = data_dir / "supply_edges.csv"

    if nodes_path.exists() and edges_path.exists():
        return pd.read_csv(nodes_path), pd.read_csv(edges_path)

    nodes_df, edges_df = generate_topology(config)
    save_topology(nodes_df, edges_df, config)
    return nodes_df, edges_df


def main() -> None:
    """Generate and save the Day 4 synthetic normal dataset."""
    config = load_config()
    nodes_df, edges_df = _load_or_generate_topology(config)
    batches_df = generate_batches(nodes_df, config)
    events_df = generate_events(batches_df, nodes_df, edges_df, config)
    save_journeys(batches_df, events_df, config)

    data_dir = Path(config["paths"]["data_dir"])
    event_counts = events_df["event_type"].value_counts().sort_index()

    print("Synthetic topology, batches, and events generated.")
    print(f"Nodes: {len(nodes_df)}")
    print(f"Edges: {len(edges_df)}")
    print(f"Batches: {len(batches_df)}")
    print(f"Events: {len(events_df)}")
    print("Event count by event_type:")
    for event_type, count in event_counts.items():
        print(f"  {event_type}: {count}")
    print(f"Nodes file: {data_dir / 'nodes.csv'}")
    print(f"Edges file: {data_dir / 'supply_edges.csv'}")
    print(f"Batches file: {data_dir / 'batches.csv'}")
    print(f"Events file: {data_dir / 'events.csv'}")


if __name__ == "__main__":
    main()
