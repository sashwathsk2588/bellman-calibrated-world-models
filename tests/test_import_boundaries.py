import ast
import pathlib

PKG_ROOT = pathlib.Path(__file__).resolve().parent.parent / "bcwm"
TRAIN_PKGS = ["data", "teacher", "world_model", "support", "calib", "stopping", "agent"]
BANNED = ("bcwm.envs", "bcwm.eval", "dm_control", "mujoco")


def _is_banned(module: str) -> bool:
    return any(module == b or module.startswith(b + ".") for b in BANNED)


def banned_imports(src: str, package: str) -> list[str]:
    """Banned modules imported by `src`; `package` is the file's dotted package (for relative imports)."""
    found = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = parts[: len(parts) - (node.level - 1)]
                base = ".".join(base + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            mods = [base] + [f"{base}.{a.name}" for a in node.names]
        else:
            continue
        found += [m for m in mods if _is_banned(m)]
    return found


def test_training_never_imports_simulator():
    assert PKG_ROOT.is_dir(), f"missing package root {PKG_ROOT}"
    for pkg in TRAIN_PKGS:
        for f in (PKG_ROOT / pkg).rglob("*.py"):
            rel = f.relative_to(PKG_ROOT.parent).with_suffix("")
            package = ".".join(rel.parts[:-1])  # dotted package containing the module
            bad = banned_imports(f.read_text(), package)
            assert not bad, f"{f} imports {bad}"


def test_checker_flags_each_import_form():
    pkg = "bcwm.agent"
    assert banned_imports("import mujoco", pkg)
    assert banned_imports("import dm_control.suite", pkg)
    assert banned_imports("import bcwm.envs.dmc as e", pkg)
    assert banned_imports("from dm_control import suite", pkg)
    assert banned_imports("from mujoco.foo import bar", pkg)
    assert banned_imports("from bcwm.eval import evaluate", pkg)
    assert banned_imports("from bcwm import envs", pkg)
    assert banned_imports("from bcwm import eval", pkg)
    assert banned_imports("from ..eval import z", pkg)
    assert banned_imports("from ..eval.evaluate import z", pkg)
    assert banned_imports("from .. import envs", pkg)
    assert banned_imports("from ... import eval", "bcwm.agent.sub")


def test_checker_ignores_comments_docstrings_and_clean_imports():
    pkg = "bcwm.agent"
    src = '"""never import mujoco or bcwm.envs"""\n# import dm_control\nx = "from bcwm.eval import y"\n'
    assert banned_imports(src, pkg) == []
    assert banned_imports("import numpy\nfrom bcwm import config\nfrom ..world_model import rssm\nfrom . import td3bc", pkg) == []
    assert banned_imports("import mujoco_like\nfrom bcwm.evaluation import x", pkg) == []
