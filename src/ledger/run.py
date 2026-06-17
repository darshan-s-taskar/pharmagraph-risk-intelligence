"""CLI for loading events into the ledger and running custody rules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config
from src.ledger.custody_rules import run_custody_rules, save_violations
from src.ledger.ledger import EventLedger


def main() -> None:
    """Load operational events, verify the ledger, and save violations."""
    config = load_config()
    data_dir = Path(config["paths"]["data_dir"])
    events_path = data_dir / "events.csv"
    batches_path = data_dir / "batches.csv"
    nodes_path = data_dir / "nodes.csv"

    for path in [events_path, batches_path, nodes_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    ledger_config = config["ledger"]
    ledger = EventLedger(
        ledger_config["sqlite_path"],
        genesis_hash=ledger_config["genesis_hash"],
    )
    events_loaded = ledger.load_from_csv(
        events_path,
        reset=bool(ledger_config["reset_on_load"]),
    )
    chain_valid = ledger.verify_chain()
    if not chain_valid:
        raise RuntimeError("Ledger hash-chain verification failed.")

    batches_df = pd.read_csv(batches_path)
    nodes_df = pd.read_csv(nodes_path)
    violations_df = run_custody_rules(ledger, batches_df, nodes_df, config)
    violations_path = save_violations(violations_df, config)
    all_events = ledger.get_all_events()
    rule_counts = violations_df["rule_name"].value_counts().sort_index()
    unique_flagged_batches = (
        0
        if violations_df.empty
        else violations_df.loc[violations_df["batch_id"] != "", "batch_id"].nunique()
    )

    print("Ledger custody validation complete.")
    print(f"Events loaded: {events_loaded}")
    print(f"Ledger record count: {len(all_events)}")
    print(f"Chain valid: {chain_valid}")
    print(f"Total violations: {len(violations_df)}")
    print(f"Unique flagged batches: {unique_flagged_batches}")
    print("Count by rule_name:")
    if rule_counts.empty:
        print("  none: 0")
    else:
        for rule_name, count in rule_counts.items():
            print(f"  {rule_name}: {count}")
    print(f"Ledger path: {ledger_config['sqlite_path']}")
    print(f"Violations path: {violations_path}")


if __name__ == "__main__":
    main()
