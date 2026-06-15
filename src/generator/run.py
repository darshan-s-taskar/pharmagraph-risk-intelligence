"""Command-line entry point for synthetic topology generation."""

from __future__ import annotations

from pathlib import Path

from src.config import load_config
from src.generator.topology import generate_topology, save_topology


def main() -> None:
    """Generate and save the Day 3 synthetic supply-chain topology."""
    config = load_config()
    nodes_df, edges_df = generate_topology(config)
    save_topology(nodes_df, edges_df, config)

    data_dir = Path(config["paths"]["data_dir"])
    role_counts = nodes_df["role"].value_counts().sort_index()

    print("Synthetic topology generated.")
    print(f"Nodes: {len(nodes_df)}")
    print(f"Edges: {len(edges_df)}")
    print("Count per role:")
    for role, count in role_counts.items():
        print(f"  {role}: {count}")
    print(f"Nodes file: {data_dir / 'nodes.csv'}")
    print(f"Edges file: {data_dir / 'supply_edges.csv'}")


if __name__ == "__main__":
    main()
