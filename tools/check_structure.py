"""Physical source/function limits with exact, justified exception ceilings."""

import ast
import tomllib
from pathlib import PurePosixPath

EXCEPTIONS = "tools/size-exceptions.toml"  # optional: exceptions to the size rules, with reasons


def maintained_source(path: str) -> bool:
    """Maintained scripts include Python, shell and extensionless Git hooks."""
    return PurePosixPath(path).suffix in {".py", ".sh"} or path.startswith(".githooks/")


def check(files: dict[str, bytes]) -> list[str]:
    """Check source snapshots, rejecting stale or insufficient exception records.

    Optional TOML tables [files."path"] and [functions."module.function"] each
    have reason and ceiling keys. Exact ceilings shrink when an item shrinks.
    """
    failures = []
    counts = {"files": {}, "functions": {}}
    raw = files.get(EXCEPTIONS, b"")
    try:
        exceptions = tomllib.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError):
        return [f"{EXCEPTIONS}:1: invalid exception configuration"]
    for path, data in files.items():
        if not maintained_source(path):
            continue
        try:
            source = data.decode("utf-8")
            counts["files"][path] = len(source.splitlines())
            if path.endswith(".py"):
                tree = ast.parse(source, filename=path)
                prefix = path.removesuffix(".py").replace("/", ".")
                _functions(tree, prefix, counts["functions"])
        except (SyntaxError, UnicodeError):
            failures.append(f"{path}:1: invalid source")
    for category, limit in (("files", 500), ("functions", 100)):
        allowed = exceptions.get(category, {})
        for name, count in counts[category].items():
            record = allowed.get(name, {})
            if count > limit and (not record.get("reason") or record.get("ceiling") != count):
                failures.append(f"{name}:1: {count} physical lines; limit {limit}; exact exception required")
        for name, record in allowed.items():
            count = counts[category].get(name, 0)
            if count <= limit or record.get("ceiling") != count or not record.get("reason"):
                failures.append(f"{name}:1: stale or invalid size exception")
    if set(exceptions) - {"files", "functions"}:
        failures.append(f"{EXCEPTIONS}:1: unknown exception category")
    return failures


def _functions(node: ast.AST, prefix: str, counts: dict[str, int]) -> None:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = f"{prefix}.{child.name}"
            if not isinstance(child, ast.ClassDef):
                start = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                counts[name] = (child.end_lineno or child.lineno) - start + 1
            _functions(child, name, counts)
        else:
            _functions(child, prefix, counts)
