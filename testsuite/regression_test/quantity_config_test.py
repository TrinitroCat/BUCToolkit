"""API and input-stub wiring for DUMP_QUANTITIES and LOG_QUANTITIES."""

import pytest
import yaml

from BUCToolkit.api.ConstrainedMolecularDynamics import ConstrainedMolecularDynamics
from BUCToolkit.api.MolecularDynamics import MolecularDynamics
from BUCToolkit.api.MonteCarlo import MonteCarlo
from BUCToolkit.api.NEB import ClimbingImageNudgedElasticBand
from BUCToolkit.api.StructureOptimization import StructureOptimization
from BUCToolkit.cli.input_stub import CONFIG_STUB


class _StopAfterConfig(Exception):
    """Sentinel raised to stop StructureOptimization.run before model loading."""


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


def _write_config(tmp_path, name, config):
    """Write a minimal API configuration without creating model outputs."""
    full_config = {
        "START": 0,
        "VERBOSE": 0,
        "DEVICE": "cpu",
        "REDIRECT": False,
        "SAVE_PREDICTIONS": False,
        "OUTPUT_ROOT": str(tmp_path / name / "output"),
        **config,
    }
    path = tmp_path / f"{name}.inp"
    path.write_text(yaml.safe_dump(full_config, sort_keys=False), encoding="utf-8")
    return str(path)


def test_input_stub_declares_base_motion_quantities():
    """Every BaseMotion-backed task section exposes both quantity fields."""
    for section in ("RELAXATION", "TRANSITION_STATE", "NEB", "MD", "MC"):
        assert CONFIG_STUB[section]["DUMP_QUANTITIES"][0] is None
        assert CONFIG_STUB[section]["LOG_QUANTITIES"][0] is None
    assert "DUMP_QUANTITIES" not in CONFIG_STUB["VIBRATION"]
    assert "LOG_QUANTITIES" not in CONFIG_STUB["VIBRATION"]


def test_structure_optimization_accepts_quantities_for_both_modes(tmp_path):
    """Relaxation and TS each receive their own quantity selections."""
    path = _write_config(
        tmp_path,
        "structure_opt",
        {
            "RELAXATION": {
                "ALGO": "CG",
                "DUMP_QUANTITIES": ["Energy", "E_diff"],
                "LOG_QUANTITIES": ["Energy", "X"],
            },
            "TRANSITION_STATE": {
                "ALGO": "DIMER",
                "DUMP_QUANTITIES": ["Energy", "Force"],
                "LOG_QUANTITIES": ["Energy", "E_diff"],
            },
        },
    )
    runner = StructureOptimization(path)

    _run_until_config(runner, "minimize")
    assert runner.Stru_Opt_config["dump_quantities"] == ["Energy", "E_diff"]
    assert runner.Stru_Opt_config["log_quantities"] == ["Energy", "X"]

    _run_until_config(runner, "ts")
    assert runner.Stru_Opt_config["dump_quantities"] == ["Energy", "Force"]
    assert runner.Stru_Opt_config["log_quantities"] == ["Energy", "E_diff"]


def test_null_quantities_use_engine_defaults(tmp_path):
    """Explicit null quantity fields preserve each engine's defaults."""
    path = _write_config(
        tmp_path,
        "null_quantities",
        {
            "MD": {
                "ENSEMBLE": "NVE",
                "MAX_STEP": 1,
                "DUMP_QUANTITIES": None,
                "LOG_QUANTITIES": None,
            },
            "MC": {
                "TYPE": "Metropolis",
                "MAXITER": 2,
                "DUMP_QUANTITIES": None,
                "LOG_QUANTITIES": None,
            },
            "NEB": {
                "ALGO": "CI-NEB",
                "N_IMAGES": 2,
                "DUMP_QUANTITIES": None,
                "LOG_QUANTITIES": None,
            },
        },
    )
    md_runner = MolecularDynamics(path)
    assert "dump_quantities" not in md_runner.MD_config
    assert "log_quantities" not in md_runner.MD_config
    md_engine = md_runner.MDType(**md_runner.MD_config)
    assert tuple(md_engine.get_dump_vars()) == ("Energy", "X", "V", "Force")

    mc_runner = MonteCarlo(path)
    assert "dump_quantities" not in mc_runner.MC_config
    assert "log_quantities" not in mc_runner.MC_config
    mc_engine = mc_runner.MCType(**mc_runner.MC_config)
    assert tuple(mc_engine.get_dump_vars()) == ("Energy", "X")

    neb_runner = ClimbingImageNudgedElasticBand(path)
    neb_configs = neb_runner.NEB_config["optimizer_configs"]
    assert "dump_quantities" not in neb_configs
    assert "log_quantities" not in neb_configs


def test_structure_optimization_uses_quantity_defaults(tmp_path):
    """Missing quantity fields fall back to the optimizer defaults."""
    path = _write_config(
        tmp_path,
        "structure_opt_default",
        {
            "RELAXATION": {"ALGO": "FIRE"},
            "TRANSITION_STATE": {
                "ALGO": "KRYLOV",
                "DUMP_QUANTITIES": None,
                "LOG_QUANTITIES": None,
            },
        },
    )
    runner = StructureOptimization(path)

    _run_until_config(runner, "minimize")
    assert runner.Stru_Opt_config["dump_quantities"] == ("Energy", "X", "Force")
    assert runner.Stru_Opt_config["log_quantities"] == (
        "Energy", "E_diff", "F_eps", "X", "X_grad",
    )

    _run_until_config(runner, "ts")
    assert runner.Stru_Opt_config["dump_quantities"] == ("Energy", "X", "Force")
    assert runner.Stru_Opt_config["log_quantities"] == (
        "Energy", "E_diff", "F_eps", "X", "X_grad",
    )


def test_molecular_dynamics_passes_quantities_to_engine(tmp_path):
    """MD selections reach the low-level engine and register the names."""
    path = _write_config(
        tmp_path,
        "md_quantities",
        {
            "MD": {
                "ENSEMBLE": "NVE",
                "MAX_STEP": 1,
                "DUMP_QUANTITIES": ["Energy", "X"],
                "LOG_QUANTITIES": ["Energy"],
            },
        },
    )
    runner = MolecularDynamics(path)
    assert runner.MD_config["dump_quantities"] == ["Energy", "X"]
    assert runner.MD_config["log_quantities"] == ["Energy"]

    engine = runner.MDType(**runner.MD_config)
    assert tuple(engine.get_dump_vars()) == ("Energy", "X")
    assert tuple(engine.get_log_vars()) == ("Energy",)


def test_constrained_molecular_dynamics_passes_quantities(tmp_path):
    """CMD selections are forwarded in the shared MD configuration."""
    path = _write_config(
        tmp_path,
        "cmd_quantities",
        {
            "MD": {
                "ENSEMBLE": "NVE",
                "CONSTR_MD_SCHEME": "BLUE_MOON",
                "MAX_STEP": 1,
                "DUMP_QUANTITIES": ["Energy", "Fc"],
                "LOG_QUANTITIES": ["Energy", "w"],
            },
        },
    )
    runner = ConstrainedMolecularDynamics(path)
    assert runner.MD_config["dump_quantities"] == ["Energy", "Fc"]
    assert runner.MD_config["log_quantities"] == ["Energy", "w"]


def test_monte_carlo_passes_quantities_to_engine(tmp_path):
    """MC selections reach the low-level engine and register the names."""
    path = _write_config(
        tmp_path,
        "mc_quantities",
        {
            "MC": {
                "TYPE": "Metropolis",
                "MAXITER": 2,
                "DUMP_QUANTITIES": ["Energy", "is_accept"],
                "LOG_QUANTITIES": ["Energy", "delta_E"],
            },
        },
    )
    runner = MonteCarlo(path)
    assert runner.MC_config["dump_quantities"] == ["Energy", "is_accept"]
    assert runner.MC_config["log_quantities"] == ["Energy", "delta_E"]

    engine = runner.MCType(**runner.MC_config)
    assert tuple(engine.get_dump_vars()) == ("Energy", "is_accept")
    assert tuple(engine.get_log_vars()) == ("Energy", "delta_E")


def test_neb_passes_quantities_to_optimizer(tmp_path):
    """NEB top-level selections override matching OPTIMIZER_CONFIGS keys."""
    path = _write_config(
        tmp_path,
        "neb_quantities",
        {
            "NEB": {
                "ALGO": "CI-NEB",
                "N_IMAGES": 2,
                "DUMP_QUANTITIES": ["Energy", "E_diff"],
                "LOG_QUANTITIES": ["Energy"],
                "OPTIMIZER_CONFIGS": {
                    "dump_quantities": ["Force"],
                    "log_quantities": ["Force"],
                },
            },
        },
    )
    runner = ClimbingImageNudgedElasticBand(path)
    optimizer_configs = runner.NEB_config["optimizer_configs"]
    assert optimizer_configs["dump_quantities"] == ["Energy", "E_diff"]
    assert optimizer_configs["log_quantities"] == ["Energy"]

    path = _write_config(
        tmp_path,
        "neb_nested_quantities",
        {
            "NEB": {
                "ALGO": "CI-NEB",
                "N_IMAGES": 2,
                "OPTIMIZER_CONFIGS": {
                    "dump_quantities": ["Force"],
                    "log_quantities": ["Force"],
                },
            },
        },
    )
    runner = ClimbingImageNudgedElasticBand(path)
    optimizer_configs = runner.NEB_config["optimizer_configs"]
    assert optimizer_configs["dump_quantities"] == ["Force"]
    assert optimizer_configs["log_quantities"] == ["Force"]
