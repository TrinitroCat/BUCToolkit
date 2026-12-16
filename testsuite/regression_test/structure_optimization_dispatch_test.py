"""Mode dispatch and ALGO validation for StructureOptimization."""

import pytest
import yaml

from BUCToolkit.api.StructureOptimization import StructureOptimization
from BUCToolkit.BatchOptim.TS import Dimer, KrylovDynamics, KrylovNewton
from BUCToolkit.BatchOptim.minimize import CG, FIRE


class _StopAfterConfig(Exception):
    """Sentinel raised to stop run() before model instantiation."""


def _make_runner(tmp_path, sections):
    """Create a StructureOptimization runner for one temporary config."""
    config = {
        "START": 0,
        "VERBOSE": 0,
        "DEVICE": "cpu",
        "REDIRECT": False,
        "SAVE_PREDICTIONS": False,
        "OUTPUT_ROOT": str(tmp_path / "output"),
        **sections,
    }
    path = tmp_path / "input.inp"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return StructureOptimization(str(path))


def _run_until_config(runner, mode):
    """Run mode selection and stop immediately before model instantiation."""
    def _stop(*args, **kwargs):
        raise _StopAfterConfig

    original = runner._instantiate_model
    runner._instantiate_model = _stop
    try:
        with pytest.raises(_StopAfterConfig):
            runner.run(object(), mode=mode)
    finally:
        runner._instantiate_model = original


@pytest.mark.parametrize(
    "algo, optimizer_class",
    [
        ("DIMER", Dimer),
        ("krylov", KrylovNewton),
        ("KRYDYN", KrylovDynamics),
    ],
)
def test_ts_algo_mapping_and_case_insensitivity(tmp_path, algo, optimizer_class):
    """TS ALGO names map case-insensitively to their optimizer classes."""
    runner = _make_runner(
        tmp_path,
        {"TRANSITION_STATE": {"ALGO": algo}},
    )
    _run_until_config(runner, "ts")
    assert runner.Stru_Opt is optimizer_class


def test_mode_dispatches_to_its_own_section(tmp_path):
    """Each run mode builds only its matching section's configuration."""
    runner = _make_runner(
        tmp_path,
        {
            "RELAXATION": {"ALGO": "CG", "ITER_SCHEME": "FR"},
            "TRANSITION_STATE": {
                "ALGO": "KRYLOV",
                "X_DIFF_ATTR": "custom_direction",
            },
        },
    )
    _run_until_config(runner, "minimize")
    assert runner.Stru_Opt is CG
    assert runner.Stru_Opt_config["iter_scheme"] == "FR"
    assert runner.require_grad is False

    _run_until_config(runner, "ts")
    assert runner.Stru_Opt is KrylovNewton
    assert "steplength" in runner.Stru_Opt_config
    assert runner.require_grad is False
    assert runner.x_diff_attr == "custom_direction"


def test_unselected_section_is_ignored(tmp_path):
    """An unsupported ALGO in the unused section does not block the run."""
    runner = _make_runner(
        tmp_path,
        {
            "RELAXATION": {"ALGO": "FIRE"},
            "TRANSITION_STATE": {"ALGO": "NOT_A_SOLVER"},
        },
    )
    _run_until_config(runner, "minimize")
    assert runner.Stru_Opt is FIRE

    runner = _make_runner(
        tmp_path,
        {
            "RELAXATION": {"ALGO": "NOT_A_SOLVER"},
            "TRANSITION_STATE": {"ALGO": "DIMER"},
        },
    )
    _run_until_config(runner, "ts")
    assert runner.Stru_Opt is Dimer


def test_invalid_ts_algo_lists_available_choices(tmp_path):
    """An unsupported TS ALGO reports the accepted choices."""
    runner = _make_runner(
        tmp_path,
        {"TRANSITION_STATE": {"ALGO": "FOO"}},
    )
    with pytest.raises(ValueError, match="TRANSITION_STATE.ALGO") as error:
        runner.run(object(), mode="ts")
    message = str(error.value)
    assert "DIMER" in message
    assert "KRYLOV" in message
    assert "KRYDYN" in message


def test_invalid_relaxation_algo_lists_available_choices(tmp_path):
    """An unsupported relaxation ALGO reports the accepted choices."""
    runner = _make_runner(
        tmp_path,
        {"RELAXATION": {"ALGO": "MIX"}},
    )
    with pytest.raises(ValueError, match="RELAXATION.ALGO") as error:
        runner.run(object(), mode="minimize")
    message = str(error.value)
    assert "CG" in message
    assert "BFGS" in message
    assert "FIRE" in message


def test_missing_algo_identifies_its_section(tmp_path):
    """A missing ALGO error names the selected section."""
    runner = _make_runner(
        tmp_path,
        {"TRANSITION_STATE": {}},
    )
    with pytest.raises(TypeError, match="TRANSITION_STATE.ALGO"):
        runner.run(object(), mode="ts")


def test_x_diff_attr_defaults_and_validation(tmp_path):
    """X_DIFF_ATTR defaults to x_dimer and rejects invalid values."""
    runner = _make_runner(
        tmp_path,
        {"TRANSITION_STATE": {"ALGO": "DIMER"}},
    )
    _run_until_config(runner, "ts")
    assert runner.x_diff_attr == "x_dimer"

    runner = _make_runner(
        tmp_path,
        {"TRANSITION_STATE": {"ALGO": "DIMER", "X_DIFF_ATTR": None}},
    )
    _run_until_config(runner, "ts")
    assert runner.x_diff_attr == "x_dimer"

    runner = _make_runner(
        tmp_path,
        {"TRANSITION_STATE": {"ALGO": "DIMER", "X_DIFF_ATTR": "direction"}},
    )
    _run_until_config(runner, "ts")
    assert runner.x_diff_attr == "direction"

    runner = _make_runner(
        tmp_path,
        {"TRANSITION_STATE": {"ALGO": "DIMER", "X_DIFF_ATTR": 3}},
    )
    with pytest.raises(TypeError, match="X_DIFF_ATTR"):
        runner.run(object(), mode="ts")

    runner = _make_runner(
        tmp_path,
        {"TRANSITION_STATE": {"ALGO": "DIMER", "X_DIFF_ATTR": " "}},
    )
    with pytest.raises(ValueError, match="X_DIFF_ATTR"):
        runner.run(object(), mode="ts")


def test_run_reports_missing_mode_section_before_model_loading(tmp_path):
    """A missing mode section is reported before model instantiation."""
    runner = _make_runner(
        tmp_path,
        {"RELAXATION": {"ALGO": "FIRE"}},
    )
    with pytest.raises(RuntimeError, match="TRANSITION_STATE"):
        runner.run(object(), mode="ts")
