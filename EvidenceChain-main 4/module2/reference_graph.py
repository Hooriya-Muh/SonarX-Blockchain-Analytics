"""
Module 2 — Reference Graph (Phase 2 Infrastructure)

Seeded lazy BFS over the repository's call/reference graph.
Used by code_first_refiner.py to structurally confirm CODE_ONLY candidates.

Design principles:
  - Seeded lazy build: only parse files that BFS actually reaches
  - Symbol identity: (file_path, symbol_name) tuples — never name-only
  - MAX_HOPS = 3 hard cap (default 2) — 4+ hops reach almost everything
  - Framework branching: Rust tree-sitter for Substrate, Go for Cosmos SDK
  - Graceful fallback: build errors return empty graph, BFS continues
"""

from __future__ import annotations

import re
from collections import deque
from pathlib import Path


_COMPARISON_OPS = {">=", ">", "<=", "<", "==", "!="}
_WRITE_CALL_HINTS = frozenset({"put", "insert", "set", "append", "store", "write", "remove", "kill", "clear", "mutate", "try_mutate", "update"})
_READ_CALL_HINTS = frozenset({"get", "contains", "exists", "lookup", "find", "iter_keys", "keys", "take"})

# ---------------------------------------------------------------------------
# tree-sitter setup — uses tree-sitter v0.21+ individual language packages
# ---------------------------------------------------------------------------
try:
    import tree_sitter_rust as _ts_rust
    import tree_sitter_go as _ts_go
    from tree_sitter import Language, Parser as _TSParser

    _RUST_LANG = Language(_ts_rust.language())
    _GO_LANG   = Language(_ts_go.language())
    _TS_OK = True
except Exception as _e:
    _TS_OK = False
    import sys as _sys
    print(
        f"[reference_graph] WARNING: tree-sitter not available ({_e}). "
        "BFS reference graph is disabled — Code-first candidates will be kept "
        "but confidence will be reduced.",
        file=_sys.stderr,
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_HOPS = 3  # absolute hard cap — never increase without architectural review

_BLOCK_PATH_HINTS: dict[str, frozenset] = {
    "substrate": frozenset(["benchmark", "benchmarking", "weights", "mock", "test"]),
    "cosmos_sdk": frozenset(["simulation", "cli", "legacy", "testutil", "_test"]),
}


# ---------------------------------------------------------------------------
# Path guard
# ---------------------------------------------------------------------------

def _is_blocked_path(file_path: str, framework: str) -> bool:
    hints = _BLOCK_PATH_HINTS.get(framework, frozenset())
    normalised = file_path.replace("\\", "/").lower()
    return any(h in normalised for h in hints)


# ---------------------------------------------------------------------------
# Iterative tree walker (avoids recursion-limit issues on large files)
# ---------------------------------------------------------------------------

def _iter_tree(root_node):
    """Yield every node in the tree using an explicit stack (depth-first)."""
    stack = [root_node]
    while stack:
        node = stack.pop()
        yield node
        # Push children in reverse so left-most child is processed first
        for child in reversed(node.children):
            stack.append(child)


def _node_text(src: str, node) -> str:
    return src[node.start_byte:node.end_byte]


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        clean = str(item).strip()
        if clean and clean not in seen:
            seen.add(clean)
            result.append(clean)
    return result


def _identifier_like_texts(src: str, node) -> list[str]:
    values: list[str] = []
    for child in _iter_tree(node):
        if child.type in {"identifier", "type_identifier"}:
            values.append(_node_text(src, child))
        elif child.type in {"scoped_identifier", "scoped_type_identifier"}:
            values.append(_node_text(src, child).split("::")[-1].strip())
        elif child.type in {"field_identifier"}:
            values.append(_node_text(src, child))
    return _dedupe(values)


def _call_name_from_text(raw: str) -> str:
    text = raw.strip()
    text = text.split("::")[-1]
    text = text.split(".")[-1]
    return text.strip()


def _call_target_info(raw: str) -> dict[str, str]:
    text = raw.strip()
    normalized = text
    while True:
        cleaned = re.sub(r"<[^<>]*>", "", normalized)
        if cleaned == normalized:
            break
        normalized = cleaned
    method = _call_name_from_text(normalized)
    segments = [segment.strip() for segment in re.split(r"::|\.", normalized) if segment.strip()]
    owner = ""
    if len(segments) >= 2:
        owner = segments[-2]
    owner = owner.strip()
    method = method.strip()
    return {
        "full": normalized,
        "owner": owner,
        "method": method,
    }


def _state_access_kind(callee: str) -> str | None:
    normalized = callee.lower()
    if normalized in _WRITE_CALL_HINTS:
        return "write"
    if normalized in _READ_CALL_HINTS:
        return "read"
    return None


# ---------------------------------------------------------------------------
# File graph builders
# ---------------------------------------------------------------------------

def _build_rust_graph(file_path: Path) -> dict:
    """
    Build a lightweight reference graph for a single Rust file.

    Returns:
      {
        "functions": {fn_name: {"line": int, "calls": [str], "refs": [str]}},
        "constants":  {const_name: {"line": int, "value": str|None}},
        "imports":    {symbol_name: source_file_hint}
      }

    Intentional limits:
      - No full trait resolution
      - No proc-macro expansion (handles #[pallet] boundaries gracefully)
      - No cross-crate traversal (within-pallet only via directory co-location)
    """
    functions: dict[str, dict] = {}
    constants: dict[str, dict] = {}
    imports:   dict[str, str]  = {}

    if not _TS_OK:
        return {"functions": functions, "constants": constants, "imports": imports}

    try:
        src = file_path.read_text(encoding="utf-8", errors="ignore")
        parser = _TSParser(_RUST_LANG)
        tree = parser.parse(src.encode())
    except Exception:
        return {"functions": functions, "constants": constants, "imports": imports}

    # Single-pass flat walk
    for node in _iter_tree(tree.root_node):
        ntype = node.type

        # --- use_declaration ---
        # e.g. "use crate::staking::impls::apply_slash;"
        if ntype == "use_declaration":
            raw = _node_text(src, node)
            parts = [p.strip().rstrip(";{}") for p in
                     raw.replace("use ", "").replace("::", "/").split("/")]
            parts = [p for p in parts if p and p not in ("crate", "super", "self", "pub")]
            if len(parts) >= 2:
                sym   = parts[-1]
                mod   = parts[-2]
                imports[sym] = str(file_path.parent / f"{mod}.rs")

        # --- const_item ---
        # e.g. "pub const MAX_NOMINATIONS: u32 = 16;"
        elif ntype == "const_item":
            name_n  = node.child_by_field_name("name")
            value_n = node.child_by_field_name("value")
            if name_n:
                constants[_node_text(src, name_n)] = {
                    "line":  node.start_point[0] + 1,
                    "value": _node_text(src, value_n) if value_n else None,
                }

        # --- function_item ---
        # Collect calls + PascalCase refs inside function body
        elif ntype == "function_item":
            name_n = node.child_by_field_name("name")
            if name_n:
                fn_name = _node_text(src, name_n)
                calls: list[str] = []
                refs:  list[str] = []
                assignments: list[dict] = []
                comparisons: list[dict] = []
                field_accesses: list[dict] = []
                call_arguments: list[dict] = []
                returns: list[dict] = []
                state_ops: list[dict] = []
                params: list[str] = []
                params_n = node.child_by_field_name("parameters")
                if params_n:
                    for param in params_n.children:
                        if param.type == "parameter":
                            for ident in _identifier_like_texts(src, param):
                                params.append(ident)
                for child in _iter_tree(node):
                    ct = child.type
                    if ct == "call_expression":
                        fn_n = child.child_by_field_name("function")
                        if fn_n:
                            target = _call_target_info(_node_text(src, fn_n))
                            fname = target["method"]
                            if fname:
                                calls.append(fname)
                                args_node = next((c for c in child.children if c.type == "arguments"), None)
                                arg_identifiers = _identifier_like_texts(src, args_node) if args_node else []
                                call_arguments.append({
                                    "line": child.start_point[0] + 1,
                                    "callee": fname,
                                    "callee_owner": target["owner"],
                                    "callee_full": target["full"],
                                    "identifiers": arg_identifiers,
                                })
                                access_kind = _state_access_kind(fname)
                                if access_kind:
                                    state_ops.append({
                                        "line": child.start_point[0] + 1,
                                        "kind": access_kind,
                                        "callee": fname,
                                        "callee_owner": target["owner"],
                                        "callee_full": target["full"],
                                        "identifiers": arg_identifiers,
                                    })
                    elif ct == "identifier":
                        ident = _node_text(src, child)
                        if ident and ident[0].isupper():
                            refs.append(ident)
                    elif ct == "let_declaration":
                        lhs = []
                        rhs = []
                        operator = None
                        if len(child.children) >= 4:
                            lhs = _identifier_like_texts(src, child.children[1])
                            operator = _node_text(src, child.children[2])
                            rhs = _identifier_like_texts(src, child.children[3])
                        assignments.append({
                            "line": child.start_point[0] + 1,
                            "lhs": lhs,
                            "rhs": rhs,
                            "operator": operator,
                        })
                    elif ct == "assignment_expression":
                        if len(child.children) >= 3:
                            assignments.append({
                                "line": child.start_point[0] + 1,
                                "lhs": _identifier_like_texts(src, child.children[0]),
                                "rhs": _identifier_like_texts(src, child.children[2]),
                                "operator": _node_text(src, child.children[1]),
                            })
                    elif ct == "binary_expression" and len(child.children) >= 3:
                        operator = _node_text(src, child.children[1]).strip()
                        if operator in _COMPARISON_OPS:
                            comparisons.append({
                                "line": child.start_point[0] + 1,
                                "lhs": _identifier_like_texts(src, child.children[0]),
                                "rhs": _identifier_like_texts(src, child.children[2]),
                                "identifiers": _dedupe(_identifier_like_texts(src, child.children[0]) + _identifier_like_texts(src, child.children[2])),
                                "operator": operator,
                            })
                    elif ct == "field_expression" and len(child.children) >= 3:
                        base = _node_text(src, child.children[0]).strip()
                        field = _node_text(src, child.children[2]).strip()
                        field_accesses.append({
                            "line": child.start_point[0] + 1,
                            "base": base,
                            "field": field,
                        })
                    elif ct == "return_expression":
                        returns.append({
                            "line": child.start_point[0] + 1,
                            "identifiers": _identifier_like_texts(src, child),
                        })
                functions[fn_name] = {
                    "line":  node.start_point[0] + 1,
                    "end_line": node.end_point[0] + 1,
                    "calls": list(dict.fromkeys(calls)),
                    "refs":  list(dict.fromkeys(refs)),
                    "params": _dedupe(params),
                    "assignments": assignments,
                    "comparisons": comparisons,
                    "field_accesses": field_accesses,
                    "call_arguments": call_arguments,
                    "returns": returns,
                    "state_ops": state_ops,
                }

    return {"functions": functions, "constants": constants, "imports": imports}


def _build_go_graph(file_path: Path) -> dict:
    """
    Build a lightweight reference graph for a single Go file.
    Returns the same schema as _build_rust_graph.
    """
    functions: dict[str, dict] = {}
    constants: dict[str, dict] = {}
    imports:   dict[str, str]  = {}

    if not _TS_OK:
        return {"functions": functions, "constants": constants, "imports": imports}

    try:
        src = file_path.read_text(encoding="utf-8", errors="ignore")
        parser = _TSParser(_GO_LANG)
        tree = parser.parse(src.encode())
    except Exception:
        return {"functions": functions, "constants": constants, "imports": imports}

    for node in _iter_tree(tree.root_node):
        ntype = node.type

        # --- import_declaration ---
        if ntype == "import_spec":
            path_n = node.child_by_field_name("path")
            if path_n:
                imp_path = _node_text(src, path_n).strip('"')
                last     = imp_path.split("/")[-1]
                imports[last] = imp_path

        # --- const_spec / var_spec ---
        elif ntype in ("const_spec", "var_spec"):
            name_n  = node.child_by_field_name("name")
            value_n = node.child_by_field_name("value")
            if name_n:
                constants[_node_text(src, name_n)] = {
                    "line":  node.start_point[0] + 1,
                    "value": _node_text(src, value_n) if value_n else None,
                }

        # --- function_declaration ---
        elif ntype == "function_declaration":
            name_n = node.child_by_field_name("name")
            if name_n:
                fn_name = _node_text(src, name_n)
                calls: list[str] = []
                refs:  list[str] = []
                assignments: list[dict] = []
                comparisons: list[dict] = []
                field_accesses: list[dict] = []
                call_arguments: list[dict] = []
                returns: list[dict] = []
                state_ops: list[dict] = []
                params: list[str] = []
                params_n = node.child_by_field_name("parameters")
                if params_n:
                    for param in params_n.children:
                        if param.type == "parameter_declaration":
                            params.extend(_identifier_like_texts(src, param))
                for child in _iter_tree(node):
                    ct = child.type
                    if ct == "call_expression":
                        fn_n = child.child_by_field_name("function")
                        if fn_n:
                            target = _call_target_info(_node_text(src, fn_n))
                            fname = target["method"]
                            if fname:
                                calls.append(fname)
                                args_node = next((c for c in child.children if c.type == "argument_list"), None)
                                arg_identifiers = _identifier_like_texts(src, args_node) if args_node else []
                                call_arguments.append({
                                    "line": child.start_point[0] + 1,
                                    "callee": fname,
                                    "callee_owner": target["owner"],
                                    "callee_full": target["full"],
                                    "identifiers": arg_identifiers,
                                })
                                access_kind = _state_access_kind(fname)
                                if access_kind:
                                    state_ops.append({
                                        "line": child.start_point[0] + 1,
                                        "kind": access_kind,
                                        "callee": fname,
                                        "callee_owner": target["owner"],
                                        "callee_full": target["full"],
                                        "identifiers": arg_identifiers,
                                    })
                    elif ct == "identifier":
                        ident = _node_text(src, child)
                        if ident and ident[0].isupper():
                            refs.append(ident)
                    elif ct == "short_var_declaration" and len(child.children) >= 3:
                        assignments.append({
                            "line": child.start_point[0] + 1,
                            "lhs": _identifier_like_texts(src, child.children[0]),
                            "rhs": _identifier_like_texts(src, child.children[2]),
                            "operator": _node_text(src, child.children[1]),
                        })
                    elif ct == "assignment_statement" and len(child.children) >= 3:
                        assignments.append({
                            "line": child.start_point[0] + 1,
                            "lhs": _identifier_like_texts(src, child.children[0]),
                            "rhs": _identifier_like_texts(src, child.children[2]),
                            "operator": _node_text(src, child.children[1]),
                        })
                    elif ct == "binary_expression" and len(child.children) >= 3:
                        operator = _node_text(src, child.children[1]).strip()
                        if operator in _COMPARISON_OPS:
                            comparisons.append({
                                "line": child.start_point[0] + 1,
                                "lhs": _identifier_like_texts(src, child.children[0]),
                                "rhs": _identifier_like_texts(src, child.children[2]),
                                "identifiers": _dedupe(_identifier_like_texts(src, child.children[0]) + _identifier_like_texts(src, child.children[2])),
                                "operator": operator,
                            })
                    elif ct == "selector_expression" and len(child.children) >= 3:
                        field_accesses.append({
                            "line": child.start_point[0] + 1,
                            "base": _node_text(src, child.children[0]).strip(),
                            "field": _node_text(src, child.children[2]).strip(),
                        })
                    elif ct == "return_statement":
                        returns.append({
                            "line": child.start_point[0] + 1,
                            "identifiers": _identifier_like_texts(src, child),
                        })
                functions[fn_name] = {
                    "line":  node.start_point[0] + 1,
                    "end_line": node.end_point[0] + 1,
                    "calls": list(dict.fromkeys(calls)),
                    "refs":  list(dict.fromkeys(refs)),
                    "params": _dedupe(params),
                    "assignments": assignments,
                    "comparisons": comparisons,
                    "field_accesses": field_accesses,
                    "call_arguments": call_arguments,
                    "returns": returns,
                    "state_ops": state_ops,
                }

    return {"functions": functions, "constants": constants, "imports": imports}


def build_file_graph(file_path: Path, framework: str) -> dict:
    """
    Build a lightweight reference graph for a single source file.
    Returns {"functions": {}, "constants": {}, "imports": {}} on any error.
    """
    try:
        if framework == "substrate":
            return _build_rust_graph(file_path)
        elif framework == "cosmos_sdk":
            return _build_go_graph(file_path)
    except Exception:
        pass
    return {"functions": {}, "constants": {}, "imports": {}}


# ---------------------------------------------------------------------------
# Quick self-test for the graph builder
# ---------------------------------------------------------------------------

def _selftest() -> bool:
    """Return True if tree-sitter parsing produces expected output."""
    if not _TS_OK:
        return False
    from pathlib import Path
    import tempfile, os

    rust_src = b"""
pub const MAX_NOMINATIONS: u32 = 16;
pub fn apply_slash(amount: u128) -> u128 {
    let x = MAX_NOMINATIONS;
    do_slash(amount)
}
"""
    with tempfile.NamedTemporaryFile(suffix=".rs", delete=False) as f:
        f.write(rust_src)
        fpath = f.name
    try:
        g = build_file_graph(Path(fpath), "substrate")
        ok = "MAX_NOMINATIONS" in g["constants"] and "apply_slash" in g["functions"]
        return ok
    finally:
        os.unlink(fpath)


# ---------------------------------------------------------------------------
# Seeded lazy BFS
# ---------------------------------------------------------------------------

def expand_from_seeds(
    seed_nodes: set[tuple[str, str]],
    repo_dir: Path,
    framework: str,
    max_hops: int = 2,
) -> dict[tuple[str, str], dict]:
    """
    Seeded lazy BFS over the repository reference graph.

    Returns
    -------
    {
      (file_path, symbol_name): {
        "hop":  int,
        "path": [(file_path, symbol_name), ...]   # seed -> ... -> target
      }
    }
    """
    actual_hops = min(max_hops, MAX_HOPS)
    ext = ".rs" if framework == "substrate" else ".go"

    graph_cache:  dict[str, dict] = {}
    symbol_index: dict[str, str]  = {}   # symbol_name -> abs_file_path (first encounter)

    def _abs(file_path: str) -> str:
        """Resolve file_path to absolute, relative to repo_dir if needed."""
        p = Path(file_path)
        if not p.is_absolute():
            p = repo_dir / p
        return str(p.resolve())

    def _lazy_load(abs_path: str) -> dict:
        """Parse file on first access; abs_path must be absolute."""
        if abs_path not in graph_cache:
            try:
                g = build_file_graph(Path(abs_path), framework)
            except Exception:
                g = {"functions": {}, "constants": {}, "imports": {}}
            graph_cache[abs_path] = g
            for sym in list(g["functions"]) + list(g["constants"]):
                symbol_index.setdefault(sym, abs_path)
        return graph_cache[abs_path]

    def _resolve_next_file(next_sym: str, cur_abs: str, cur_graph: dict) -> str:
        # 1. Import hint from use/import declarations
        import_hint = cur_graph.get("imports", {}).get(next_sym)
        if import_hint:
            hint_abs = _abs(import_hint)
            if Path(hint_abs).exists():
                return hint_abs

        # 2. Already-loaded symbol index
        if next_sym in symbol_index:
            return symbol_index[next_sym]

        # 3. Directory co-location — lazy-load siblings
        cur_dir = Path(cur_abs).parent
        if cur_dir.exists():
            for sibling in cur_dir.glob(f"*{ext}"):
                sib_str = str(sibling)
                if sib_str not in graph_cache and not _is_blocked_path(sib_str, framework):
                    _lazy_load(sib_str)
                if next_sym in symbol_index:
                    return symbol_index[next_sym]

        # 4. Fallback: same file
        return cur_abs

    # All internal BFS state uses ABSOLUTE paths.
    # Seed nodes may have relative paths → resolve upfront.
    reachable: dict[tuple[str, str], dict] = {}
    queue: deque = deque()

    for node in seed_nodes:
        rel_file, sym_name = node
        if not rel_file:
            continue
        abs_file = _abs(rel_file)
        abs_node = (abs_file, sym_name)

        g = _lazy_load(abs_file)
        if abs_node not in reachable:
            reachable[abs_node] = {"hop": 0, "path": [abs_node]}
            queue.append((abs_node, [abs_node]))

        # Substrate stores PoS parameters as #[pallet::storage] type aliases.
        # Tree-sitter sees them as type_alias_item (not function_item/const_item),
        # so they have no outgoing call/ref edges.  When the seed symbol isn't in
        # the graph, expand seeds to ALL functions in the same file so BFS can
        # traverse the pallet's call graph and reach the constants those functions
        # reference.
        if sym_name not in g["functions"] and sym_name not in g["constants"]:
            for fn_name in g["functions"]:
                fn_node = (abs_file, fn_name)
                if fn_node not in reachable:
                    reachable[fn_node] = {"hop": 0, "path": [fn_node]}
                    queue.append((fn_node, [fn_node]))

    while queue:
        (cur_file, cur_sym), cur_path = queue.popleft()
        hop = len(cur_path) - 1

        if hop >= actual_hops:
            continue
        if _is_blocked_path(cur_file, framework):
            continue

        cur_graph = _lazy_load(cur_file)

        fn_info   = cur_graph["functions"].get(cur_sym, {})
        next_syms = fn_info.get("calls", []) + fn_info.get("refs", [])

        const_info = cur_graph["constants"].get(cur_sym, {})
        if const_info.get("value"):
            next_syms = next_syms + re.findall(r"\b[A-Z][A-Za-z0-9_]+\b",
                                                const_info["value"])

        for next_sym in next_syms:
            next_file = _resolve_next_file(next_sym, cur_file, cur_graph)
            if next_file != cur_file:
                _lazy_load(next_file)

            next_node = (next_file, next_sym)
            if next_node not in reachable:
                next_path = cur_path + [next_node]
                reachable[next_node] = {"hop": hop + 1, "path": next_path}
                queue.append((next_node, next_path))

    return reachable
