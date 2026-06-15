"""Tests for configuration loading."""

from src.config import load_config


def test_load_config_contains_project_name():
    config = load_config()
    assert "project" in config
    assert config["project"]["name"] == "PharmaGraph-Integrity"