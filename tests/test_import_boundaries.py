import pathlib
TRAIN_PKGS = ["data", "teacher", "world_model", "support", "calib", "stopping", "agent"]
def test_training_never_imports_simulator():
    for pkg in TRAIN_PKGS:
        for f in pathlib.Path("bcwm", pkg).rglob("*.py"):
            src = f.read_text()
            for bad in ("bcwm.envs", "bcwm.eval", "dm_control", "mujoco"):
                assert bad not in src, f"{f} imports {bad}"
