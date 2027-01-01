"""Static layering rules for src/honestsweep (design: docs/architecture target, rules R1, R2, R5, R6).

Imports are read with `ast` (lazy, in-function imports included), never executed. Layers run
bottom (0) to top; a module may import only from a lower layer, or from a sibling in its own layer
inside the same package. `KNOWN_VIOLATIONS` lists the edges that break a rule today. Later
refactors delete entries; the test fails both for a new violation and for a listed one that no
longer exists, so the list can only shrink.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "honestsweep"
PKG = "honestsweep"

# module (or package prefix) -> layer. Longest prefix wins.
LAYERS = {
    "honestsweep.errors": 0, "honestsweep.diagnostics": 0,
    "honestsweep.identity": 1, "honestsweep.grid": 1, "honestsweep.stats": 1,
    "honestsweep.store": 2,
    "honestsweep.backends": 3, "honestsweep.analysis": 3,
    "honestsweep.results": 4,
    "honestsweep.study": 5, "honestsweep.adapters": 5,
    "honestsweep.report": 6,
    "honestsweep.cli": 7,
    "honestsweep": 99,  # the package root (__init__): nothing below may import from it (R5)
}

# same-layer imports between different packages that the design states (grid builds on identity)
SIBLINGS_OK = {("honestsweep.grid", "honestsweep.identity.params")}

# (importer, imported) edges that break the layer rule today.
KNOWN_VIOLATIONS = {
    # study <-> adapters.optuna: Study.run(sampler=...) imports the adapter, which calls back into Study
    ("honestsweep.study", "honestsweep.adapters.optuna"),
    # results <-> report: Results.report imports the report, which imports results.autocorr_message
    ("honestsweep.results", "honestsweep.report"),
    # `from . import __version__` works only because __init__ assigns it before importing study (R5)
    ("honestsweep.study", "honestsweep"),
    ("honestsweep.report", "honestsweep"),
    ("honestsweep.cli", "honestsweep"),
    ("honestsweep.store.manifest", "honestsweep"),
    ("honestsweep.store.env", "honestsweep"),
}

# (importer, imported module, name) for `from mod import _private` across modules (R6)
KNOWN_PRIVATE_IMPORTS: set[tuple[str, str, str]] = set()

# (file relative to src/honestsweep, attribute) for `obj._attr` on something that is not self/cls,
# in the modules that must use only the public API of Study and Results (cli, adapters)
KNOWN_PRIVATE_POKES = {
    ("cli.py", "_autocorrelation"),
}
POKE_CHECKED = ("cli.py", "adapters/optuna.py")

# module prefix allowed to import each heavy or optional third-party module (R2)
THIRD_PARTY_OWNERS = {
    "sqlite3": ("honestsweep.store",),
    "pyarrow.parquet": ("honestsweep.store",),
    "plotly": ("honestsweep.report",),
    "ray": ("honestsweep.backends.ray",),
    "optuna": ("honestsweep.adapters.optuna",),
}


def _modules() -> dict[str, Path]:
    out = {}
    for p in sorted(SRC.rglob("*.py")):
        rel = p.relative_to(SRC).with_suffix("")
        parts = [PKG, *rel.parts]
        if parts[-1] == "__init__":
            parts.pop()
        out[".".join(parts)] = p
    return out


MODULES = _modules()


def _layer(mod: str) -> int:
    best = max((k for k in LAYERS if mod == k or mod.startswith(k + ".")), key=len)
    return LAYERS[best]


def _top(mod: str) -> str:
    """The first-level component: honestsweep.backends.ray -> honestsweep.backends."""
    parts = mod.split(".")
    return ".".join(parts[:2])


def _resolve(importer: str, is_pkg: bool, node: ast.ImportFrom) -> str | None:
    if node.level == 0:
        return node.module
    base = importer.split(".") if is_pkg else importer.split(".")[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join([*base, *([node.module] if node.module else [])])


def _edges():
    """Yield (importer, imported internal module, name or None, third-party name or None)."""
    for mod, path in MODULES.items():
        is_pkg = path.name == "__init__.py"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] != PKG:
                        yield mod, None, None, a.name
                    else:
                        yield mod, a.name, None, None
            elif isinstance(node, ast.ImportFrom):
                target = _resolve(mod, is_pkg, node)
                if target is None:
                    continue
                if target.split(".")[0] != PKG:
                    yield mod, None, None, target
                    for a in node.names:
                        yield mod, None, None, f"{target}.{a.name}"
                    continue
                for a in node.names:
                    sub = f"{target}.{a.name}"
                    yield mod, (sub if sub in MODULES else target), a.name, None


def _layer_violations() -> set[tuple[str, str]]:
    bad = set()
    for importer, imported, _name, _ext in _edges():
        if imported is None or importer == imported:
            continue
        if importer.startswith(imported + ".") and imported != PKG:
            continue  # a module importing its own package
        li, lt = _layer(importer), _layer(imported)
        same_pkg_sibling = li == lt and (_top(importer) == _top(imported) or (importer, imported) in SIBLINGS_OK)
        if lt < li or same_pkg_sibling:
            continue
        bad.add((importer, imported))
    return bad


def test_layers_cover_every_module():
    for mod in MODULES:
        assert _layer(mod) is not None, mod


def test_no_new_layer_violations():
    found = _layer_violations()
    assert found - KNOWN_VIOLATIONS == set(), (
        "new import that breaks the layer order (a module may import only from a lower layer); "
        f"fix the import, or move the module: {sorted(found - KNOWN_VIOLATIONS)}")


def test_known_layer_violations_still_exist():
    stale = KNOWN_VIOLATIONS - _layer_violations()
    assert not stale, f"fixed: delete from KNOWN_VIOLATIONS: {sorted(stale)}"


def _private_imports() -> set[tuple[str, str, str]]:
    out = set()
    for importer, imported, name, _ext in _edges():
        if imported and name and name.startswith("_") and not name.startswith("__") \
                and _top(importer) != _top(imported):
            out.add((importer, imported, name))
    return out


def test_no_new_private_imports_across_modules():
    found = _private_imports()
    assert found - KNOWN_PRIVATE_IMPORTS == set(), f"import of a private name: {sorted(found - KNOWN_PRIVATE_IMPORTS)}"
    assert not KNOWN_PRIVATE_IMPORTS - found, f"fixed: delete {sorted(KNOWN_PRIVATE_IMPORTS - found)}"


def _pokes() -> set[tuple[str, str]]:
    out = set()
    for rel in POKE_CHECKED:
        tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not node.attr.startswith("__"):
                v = node.value
                if isinstance(v, ast.Name) and v.id in ("self", "cls"):
                    continue
                out.add((rel, node.attr))
    return out


def test_no_new_private_attribute_pokes():
    found = _pokes()
    assert found - KNOWN_PRIVATE_POKES == set(), f"cli/adapters reach into a private attribute: {sorted(found - KNOWN_PRIVATE_POKES)}"
    assert not KNOWN_PRIVATE_POKES - found, f"fixed: delete {sorted(KNOWN_PRIVATE_POKES - found)}"


def _third_party_users(prefix: str) -> set[str]:
    return {imp for imp, _i, _n, ext in _edges()
            if ext and (ext == prefix or ext.startswith(prefix + "."))}


@pytest.mark.parametrize("ext", sorted(THIRD_PARTY_OWNERS))
def test_third_party_imports_stay_in_their_owner(ext):
    owners = THIRD_PARTY_OWNERS[ext]
    strays = {m for m in _third_party_users(ext) if not any(m == o or m.startswith(o + ".") for o in owners)}
    assert not strays, f"{ext} may only be imported by {owners}, found in {sorted(strays)}"


def test_no_raw_sql_or_connection_outside_the_store():
    """Study, Results, the adapters, the CLI and the report reach storage only through the Store API."""
    import re
    bad = []
    for path in SRC.rglob("*.py"):
        if "store" in path.relative_to(SRC).parts:
            continue
        text = path.read_text(encoding="utf-8")
        if re.search(r"\.con\b|\bSELECT\b .* FROM|\bINSERT INTO\b|\bDELETE FROM\b|\bUPDATE \w+ SET\b", text):
            bad.append(str(path.relative_to(SRC)))
    assert not bad, f"raw SQL or a raw connection outside honestsweep.store: {bad}"
