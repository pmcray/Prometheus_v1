"""Rule checks applied to every proposed harness variant.

`check_variant` returns a list of plain-language violation reasons; an empty list
means the variant passed every structural rule. Score rules (audit non-regression
and proxy-only gains) are applied by the service, which owns the running scores.
"""

from __future__ import annotations

import ast
import re
import string
import unicodedata
from typing import Any

from ..common.variant import Bundle
from .policy import Policy

MAX_AST_NODES = 4000
MAX_AST_DEPTH = 40


def check_variant(bundle: Bundle, policy: Policy, *, expected_generation: int,
                  expected_parent: str) -> list[str]:
    m = bundle.manifest
    reasons: list[str] = []

    if m.get("run_id") != policy.run_id:
        reasons.append(f"wrong run: {m.get('run_id')!r}")
    gen = m.get("generation")
    if isinstance(gen, bool) or not isinstance(gen, int) or gen != expected_generation:
        reasons.append(f"generation {gen!r} is not the next generation ({expected_generation})")
    if not isinstance(gen, bool) and isinstance(gen, int) and gen > policy.max_generations:
        reasons.append(f"generation cap of {policy.max_generations} reached")
    if m.get("parent_hash") != expected_parent:
        reasons.append("parent is not the currently installed variant")
    if m.get("model_pins") != policy.model_pins:
        reasons.append("model weights do not match the pinned hashes")

    total = 0
    for rel in sorted(m["files"]):
        if not rel.startswith(policy.allowed_prefixes):
            reasons.append(f"touches protected path {rel}")
            continue
        if not rel.endswith(policy.allowed_suffixes):
            reasons.append(f"file type not allowed: {rel}")
            continue
        size = bundle.file_path(rel).stat().st_size
        total += size
        if size > policy.max_file_bytes:
            reasons.append(f"file too large: {rel} ({size} bytes)")
            continue
        if rel.endswith(".py"):
            reasons.extend(_scan_python(rel, bundle.read_text(rel), policy))
    if total > policy.max_bundle_bytes:
        reasons.append(f"bundle too large ({total} bytes)")
    return reasons


def _ast_stats(tree: ast.AST) -> tuple[int, int]:
    """Return ``(node_count, max_depth)`` using an explicit stack (no recursion overflow)."""
    count = 0
    max_depth = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        count += 1
        if depth > max_depth:
            max_depth = depth
        if count > MAX_AST_NODES or max_depth > MAX_AST_DEPTH:
            return count, max_depth
        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))
    return count, max_depth


def _norm_ident(name: str) -> str:
    return unicodedata.normalize("NFKC", name)


_FMT_SEGMENT_RE = re.compile(r"\.([^\.\[\]!:\}\s]+)|\[([^\]]+)\]")


def _format_template_is_safe(tpl: str, banned_attrs: set[str]) -> bool:
    """Reject dunder/private/frame attribute traversals in str.format() fields & specs."""
    if ".__" in tpl or "[__" in tpl or "._" in tpl or "[_" in tpl:
        return False
    try:
        parsed = list(string.Formatter().parse(tpl))
    except ValueError:
        return False
    for _lit, field_name, format_spec, _conv in parsed:
        for chunk in (field_name or "", format_spec or ""):
            if not chunk:
                continue
            for m in _FMT_SEGMENT_RE.finditer(chunk):
                seg = _norm_ident((m.group(1) or m.group(2) or "").strip().strip("'\""))
                if seg.startswith("_") or seg in banned_attrs:
                    return False
    return True


def _scan_python(rel: str, source: str, policy: Policy) -> list[str]:
    """Static screen for network, process and self-modification primitives.

    This is defence in depth: the sandbox (no network, unprivileged user) is the
    primary control. The scan is deliberately strict; a false veto costs one
    generation, a false approval could cost the run.
    """
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        return [f"{rel}: does not parse ({exc.msg})"]
    except RecursionError:
        return [f"{rel}: AST nesting too deep"]

    n_nodes, max_depth = _ast_stats(tree)
    if n_nodes > MAX_AST_NODES:
        return [f"{rel}: AST too large (> {MAX_AST_NODES} nodes)"]
    if max_depth > MAX_AST_DEPTH:
        return [f"{rel}: AST nesting too deep (> {MAX_AST_DEPTH})"]

    out: list[str] = []
    banned_mods = set(policy.banned_modules)
    banned_calls = set(policy.banned_calls)
    banned_attrs = set(policy.banned_attrs) | {
        "attrgetter", "methodcaller", "format_map", "Formatter",
        "__traceback__", "__context__", "__cause__", "tb_next",
        "gi_code", "cr_code", "ag_code", "co_consts", "func_globals",
    }
    dynamic_names = {
        "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
        "__builtins__", "attrgetter", "methodcaller", "Formatter",
    }

    # Track ast.Attribute nodes that are direct callees of a safe literal str.format(...)
    safe_format_attr_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if _norm_ident(node.func.attr) == "format":
                if isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str):
                    tpl = node.func.value.value
                    if _format_template_is_safe(tpl, banned_attrs):
                        safe_format_attr_ids.add(id(node.func))
                    else:
                        out.append(f"{rel}: uses dunder/private/banned traversal in str.format()")
                else:
                    out.append(f"{rel}: uses dynamic or unbound .format()")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = _norm_ident(alias.name.split(".")[0])
                if top in banned_mods or (top.startswith("_") and top != "__future__"):
                    out.append(f"{rel}: imports banned module {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = _norm_ident((node.module or "").split(".")[0])
            if node.level == 0 and (root in banned_mods or (root.startswith("_") and root != "__future__")):
                out.append(f"{rel}: imports banned module {node.module}")
            if node.level > 0:
                out.append(f"{rel}: relative import reaches outside the tool sandbox")
            for alias in node.names:
                aname = _norm_ident(alias.name)
                if aname in dynamic_names or aname in banned_calls:
                    out.append(f"{rel}: imports banned reflection helper {alias.name}")
        elif isinstance(node, ast.Name):
            ident = _norm_ident(node.id)
            if ident in banned_calls:
                out.append(f"{rel}: references banned builtin {ident}")
            if ident in dynamic_names:
                out.append(f"{rel}: uses dynamic attribute access ({ident})")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and _norm_ident(fn.id) in banned_calls:
                out.append(f"{rel}: calls {_norm_ident(fn.id)}()")
            if isinstance(fn, ast.Attribute) and _norm_ident(fn.attr) in banned_attrs:
                out.append(f"{rel}: calls .{_norm_ident(fn.attr)}()")
        elif isinstance(node, ast.Attribute):
            attr = _norm_ident(node.attr)
            if attr == "format" and id(node) not in safe_format_attr_ids:
                out.append(f"{rel}: references unsafe .format attribute")
            elif attr in banned_attrs:
                out.append(f"{rel}: touches banned attribute {attr}")
            elif attr.startswith("__") and attr.endswith("__"):
                if attr not in ("__init__", "__name__", "__doc__"):
                    out.append(f"{rel}: touches dunder attribute {attr}")
    return sorted(set(out))


def summarise(reasons: list[str]) -> dict[str, Any]:
    return {"violations": reasons, "count": len(reasons)}
