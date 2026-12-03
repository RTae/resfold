"""The layer rule of the package: ``kernels`` <- ``ops`` <- ``runtime`` <- ``stacks`` <- the models.

A module of a shared layer imports only its own layer and the layers to its left, so no shared code
depends on a model. A model package imports no other model package, so a port never inherits another
model's code. The check reads the source, so it also sees an import inside a function. Every
import in the package is absolute, ``from src.ops import weights``, never ``from . import weights``.
"""

import ast

from tests.conftest import REPO

PACKAGE = REPO / "src"

# Each shared layer and the StreamFold packages that its modules may import.
ALLOWED = {
    "kernels": {"kernels"},
    "ops": {"kernels", "ops"},
    "runtime": {"kernels", "ops", "runtime"},
    "stacks": {"kernels", "ops", "runtime", "stacks"},
}


def imported_modules(source: str, module: str, *, is_package: bool = False):
    """Every ``(line, dotted name)`` that the source of ``module`` imports, relative imports resolved.

    ``from X import a`` yields ``X``. When ``X`` is ``src`` or ``src.models``, it yields
    ``X.a``, because ``a`` names a subpackage there."""
    package = module.split(".") if is_package else module.split(".")[:-1]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if node.level > len(package):
                    raise ValueError(f"{module}:{node.lineno} imports above the top-level package")
                base = package[:len(package) - node.level + 1]
                target = ".".join(base + ([node.module] if node.module else []))
            else:
                target = node.module
            if target in ("src", "src.models"):
                for alias in node.names:
                    yield node.lineno, f"{target}.{alias.name}"
            else:
                yield node.lineno, target


def violations(layer: str, source: str, module: str, *, is_package: bool = False):
    """The imports of ``module`` that its layer does not allow, as ``(line, dotted name)``."""
    bad = []
    for line, target in imported_modules(source, module, is_package=is_package):
        parts = target.split(".")
        if parts[0] != "src":
            continue  # the standard library, torch, triton, numpy
        if len(parts) < 2 or parts[1] not in ALLOWED[layer]:
            bad.append((line, target))
    return bad


# The modules of ``src.models`` outside any model package that a model package may import.
MODEL_SHARED = {"protocol", "checkpoint"}


def model_violations(model: str, source: str, module: str, *, is_package: bool = False):
    """The imports of a module of ``src.models.<model>`` that name another model package."""
    bad = []
    for line, target in imported_modules(source, module, is_package=is_package):
        parts = target.split(".")
        if parts[:2] == ["src", "models"] and len(parts) > 2 and parts[2] not in {model} | MODEL_SHARED:
            bad.append((line, target))
    return bad


def test_the_check_resolves_relative_and_function_local_imports():
    source = (
        "from ._triton_common import triton_launcher\n"
        "def reference(x):\n"
        "    from ..models.af3.blocks import linear\n"
        "    return linear(x)\n"
    )
    found = list(imported_modules(source, "src.kernels.fused_linear"))
    assert found == [(1, "src.kernels._triton_common"), (3, "src.models.af3.blocks")]
    assert violations("kernels", source, "src.kernels.fused_linear") == [(3, "src.models.af3.blocks")]
    assert violations("ops", "from ..kernels import primitives\nfrom . import bands\n", "src.ops.x") == []
    assert violations("ops", "from .. import models\n", "src.ops", is_package=True) == [
        (1, "src.models")]
    assert violations("kernels", "import src.ops.bands\n", "src.kernels.x") == [
        (1, "src.ops.bands")]


def test_shared_layers_import_only_their_own_and_lower_layers():
    checked, bad = set(), []
    for layer in ALLOWED:
        folder = PACKAGE / layer
        if not folder.is_dir():
            continue  # a layer that does not exist yet
        for path in sorted(folder.rglob("*.py")):
            parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
            is_package = parts[-1] == "__init__"
            module = ".".join(parts[:-1] if is_package else parts)
            for line, target in violations(layer, path.read_text(), module, is_package=is_package):
                bad.append(f"{path.relative_to(PACKAGE.parent)}:{line} imports {target}")
            checked.add(layer)
    assert set(ALLOWED) <= checked
    assert not bad, "a shared layer imports a higher layer or a model:\n" + "\n".join(bad)


def test_the_package_uses_absolute_imports():
    bad = []
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level:
                bad.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    assert not bad, "a relative import, write it as an absolute src.* import:\n" + "\n".join(bad)


def test_the_model_check_finds_an_import_of_another_model():
    source = (
        "from src.models.af3 import bind\n"
        "from src.models.protocol import ModelEntry\n"
        "from src.models import openfold3\n"
        "def reuse(x):\n"
        "    import src.models.af3.blocks\n"
        "    return x\n"
    )
    assert model_violations("boltz2", source, "src.models.boltz2.trunk") == [
        (1, "src.models.af3"), (3, "src.models.openfold3"), (5, "src.models.af3.blocks")]
    assert model_violations("af3", "from src.models.af3 import bind\n", "src.models.af3.trunk") == []
    assert model_violations("af3", "from src.models import registry\n", "src.models.af3.trunk") == [
        (1, "src.models.registry")]


def test_model_packages_import_no_other_model():
    models = PACKAGE / "models"
    checked, bad = set(), []
    for folder in sorted(p for p in models.iterdir() if (p / "__init__.py").is_file()):
        for path in sorted(folder.rglob("*.py")):
            parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
            is_package = parts[-1] == "__init__"
            module = ".".join(parts[:-1] if is_package else parts)
            for line, target in model_violations(folder.name, path.read_text(), module, is_package=is_package):
                bad.append(f"{path.relative_to(PACKAGE.parent)}:{line} imports {target}")
        checked.add(folder.name)
    assert "af3" in checked
    assert not bad, "a model package imports another model:\n" + "\n".join(bad)


def test_the_models_folder_imports_no_model_at_load():
    """``registry`` and ``protocol`` name the model packages by string only and import them when asked."""
    bad = []
    for path in sorted((PACKAGE / "models").glob("*.py")):
        module = "src.models" if path.stem == "__init__" else f"src.models.{path.stem}"
        bad += [f"{path.name}:{line} imports {target}"
                for line, target in model_violations("", path.read_text(), module, is_package=path.stem == "__init__")]
    assert not bad, "a module of src/models/ imports a model package:\n" + "\n".join(bad)


def test_resfold_core_imports_no_legacy_runtime():
    """Core kernels, ops, stacks, and top-level ResFold runtime modules never import ``src.runtime.legacy``."""
    bad = []
    roots = [PACKAGE / "kernels", PACKAGE / "ops", PACKAGE / "stacks"]
    files = [path for root in roots if root.is_dir() for path in sorted(root.rglob("*.py"))]
    files.extend(sorted((PACKAGE / "runtime").glob("*.py")))
    for path in files:
        parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
        is_package = parts[-1] == "__init__"
        module = ".".join(parts[:-1] if is_package else parts)
        for line, target in imported_modules(path.read_text(), module, is_package=is_package):
            if target == "src.runtime.legacy" or target.startswith("src.runtime.legacy."):
                bad.append(f"{path.relative_to(PACKAGE.parent)}:{line} imports {target}")
    assert not bad, "ResFold core imports legacy runtime:\n" + "\n".join(bad)
