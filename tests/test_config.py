from pathlib import Path

import pytest
from pydantic import ValidationError

from rsi_ab.config import ExperimentConfig, PopulationConfig, StoreTargetConfig, load_config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


@pytest.mark.parametrize("yaml_path", sorted(CONFIG_DIR.glob("*.yaml")))
def test_all_example_configs_validate(yaml_path: Path) -> None:
    cfg = load_config(yaml_path)
    assert cfg.name
    assert cfg.target.control_url
    assert cfg.target.treatment_url
    assert cfg.simulation.llm_profile in cfg.llm_profiles


def test_traffic_grounded_requires_paths() -> None:
    with pytest.raises(ValidationError):
        PopulationConfig(mode="traffic_grounded")


def test_byop_requires_agents_file() -> None:
    with pytest.raises(ValidationError):
        PopulationConfig(mode="byop")


def test_missing_profile_reference_fails() -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig(
            name="bad",
            target=StoreTargetConfig(control_url="http://localhost:1", treatment_url="http://localhost:2"),
            population=PopulationConfig(mode="cold_start"),
            llm_profiles={},
        )
