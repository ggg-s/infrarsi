"""Validate parameters and enforce the observed-function edit boundary."""
import ast
import difflib
import textwrap


def locate(root, key):
    """Return a bounded editing site within a package."""
    file, symbol = key.split(":")
    path = (root / file).resolve()
    if not path.is_relative_to(root.resolve()) or path.suffix != ".py":
        raise ValueError(f"Invalid source path: {file}")
    text = path.read_text()
    node = ast.parse(text, filename=str(path))
    for name in symbol.split("."):
        matches = [n for n in node.body if getattr(n, "name", None) == name]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous or absent symbol: {key}")
        node = matches[0]
    if not isinstance(node, ast.FunctionDef) or node.body[0].lineno == node.lineno:
        raise ValueError(f"Expected a multi-line synchronous function: {key}")
    lines = text.splitlines(keepends=True)
    return path, lines, node


def configure(proposal, current, space):
    changes = proposal.get("params")
    if (not proposal.get("hypothesis") or not proposal.get("prediction") or
            proposal.get("edits") or not isinstance(changes, dict) or not changes):
        raise ValueError("Expected a config hypothesis, prediction and params only")
    for key, value in changes.items():
        types = (str,) if key == "execution-mode" else (int, bool)
        if type(value) not in types or not any(
                type(v) is type(value) and v == value for v in space.get(key, ())):
            raise ValueError(f"Outside parameter search space: {key}")
    if {**current, **changes} == current:
        raise ValueError("Unchanged parameters")
    return {**current, **changes}


def apply_edits(root, proposal, allowed, offline_mode=False):
    """Restrict edits to observed functions, validate syntax and preserve surrounding code."""
    originals = {}
    if not proposal.get("hypothesis") or not proposal.get("prediction") or not proposal.get("edits"):
        raise ValueError("Proposal requires a hypothesis, prediction and edits")
    for edit in proposal["edits"]:
        if not isinstance(edit, dict) or not all(isinstance(edit.get(key), str)
                                                 for key in ("site", "old", "new")):
            raise ValueError("Each edit needs string fields site, old and new")
        key = edit["site"]
        if key not in allowed:
            raise ValueError(f"Site was not observed: {key}")
        path, lines, node = locate(root, key)
        originals.setdefault(path, "".join(lines))
        first = node.lineno - 1 if offline_mode else node.body[0].lineno - 1
        before = "".join(lines[first:node.end_lineno])
        if not edit["old"].strip() or before.count(edit["old"]) != 1:
            raise ValueError("Expected a single exact match in the allowed body")
        after = before.replace(edit["old"], edit["new"], 1)
        changed = "".join(lines[:first]) + after + "".join(lines[node.end_lineno:])
        compile(changed, str(path), "exec")
        if not offline_mode:
            fragment = ast.parse(textwrap.dedent(after))
            if any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(fragment)):
                raise ValueError("Imports are outside the edit scope")
            for line in after.splitlines():
                if line.strip() and len(line) - len(line.lstrip()) <= node.col_offset:
                    raise ValueError("Edit escaped the function body")
        path.write_text(changed)
    if all(path.read_text() == initial for path, initial in originals.items()):
        raise ValueError("No source changes")


def diff(base, root, sites):
    patch = []
    for file in sorted({s.split(":")[0] for s in sites}):
        patch.extend(difflib.unified_diff(
            (base / file).read_text().splitlines(True),
            (root / file).read_text().splitlines(True),
            fromfile="a/" + file, tofile="b/" + file,
        ))
    return "".join(patch)
