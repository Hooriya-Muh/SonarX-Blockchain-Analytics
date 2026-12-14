"""
path_a_extractor.py — Pattern Registry + Tree-sitter (Cosmos SDK / Substrate)

For known frameworks (cosmos_sdk, substrate) we use deterministic AST queries
via Tree-sitter to locate symbols and extract raw_value + lineage without any
ML model. Results have confidence=1.0 and training_candidate=False.

Tree-sitter grammars required:
    pip install tree-sitter tree-sitter-go tree-sitter-rust
"""

import json
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# M5 vocabulary normalisers
# Maps Module 1 LLaMA output vocabulary → Module 5 canonical vocabulary.
# Unknown values fall back to "other".
# ---------------------------------------------------------------------------
_RULE_TYPE_MAP: dict[str, str] = {
    # Direct matches
    "slashing": "slashing", "rewards": "rewards", "unbonding": "unbonding",
    "liveness": "liveness", "governance": "governance", "fees": "fees", "other": "other",
    # Common M1 synonyms
    "reward": "rewards", "penalty": "slashing", "penalization": "slashing",
    "punishment": "slashing", "transaction": "fees", "fee": "fees",
    "consensus": "liveness", "safety": "liveness", "finality": "liveness",
    "bonding": "unbonding", "staking": "other",
}

_UNIT_MAP: dict[str, str] = {
    # Direct matches
    "%": "%", "bps": "bps", "permill": "permill",
    "seconds": "seconds", "epochs": "epochs", "blocks": "blocks",
    "token": "token", "other": "other",
    # Common M1 synonyms — framework-agnostic
    "tokens": "token",
    "second": "seconds", "s": "seconds",
    "block": "blocks", "slot": "blocks", "slots": "blocks",
    "epoch": "epochs", "era": "epochs",
    "null": "other", "none": "other", "n/a": "other",
    "hours": "other", "days": "other", "ms": "other",
}

# Cosmos SDK micro-denom prefix pattern: uatom, uosmo, uevmos, uinj, …
_MICRO_DENOM_RE = re.compile(r"^u[a-z]{2,8}$")
# Short ticker pattern: atom, osmo, inj, evmos, dot, ksm, bnb, …
_TICKER_RE = re.compile(r"^[a-z]{2,6}$")


def _norm_rule_type(raw: str | None) -> str:
    if not raw:
        return "other"
    return _RULE_TYPE_MAP.get(str(raw).strip().lower(), "other")


def _norm_unit(raw: str | None) -> str:
    if not raw:
        return "other"
    v = str(raw).strip().lower()
    if v in _UNIT_MAP:
        return _UNIT_MAP[v]
    # Cosmos SDK micro-denomination (uatom, uosmo, …) and bare tickers (atom, dot, …)
    if _MICRO_DENOM_RE.match(v) or _TICKER_RE.match(v):
        return "token"
    return "other"

# ---------------------------------------------------------------------------
# Test / mock / bench file filter
# ---------------------------------------------------------------------------
_SKIP_PATH_FRAGMENTS = frozenset({
    "/test/", "/tests/", "/mock/", "/mocks/", "/bench/", "/benches/",
    "/fixture/", "/fixtures/", "/spec/", "/specs/", "/example/", "/examples/",
    "/integration/",
    "/templates/", "/template/",    # SDK boilerplate — not actual runtime parameters
})
_SKIP_NAME_SUFFIXES = ("_test.rs", "_test.go", "_mock.rs", "_mock.go",
                        "_bench.rs", "_bench.go")
_SKIP_NAME_PREFIXES = ("test_", "mock_", "bench_")
# Exact bare filenames that are always test/mock infrastructure
_SKIP_EXACT_NAMES = frozenset({
    "mock.rs", "test.rs", "tests.rs", "bench.rs", "benches.rs",
    "mock.go", "test_helpers.go", "helpers_test.go",
})


def _is_test_file(path: Path) -> bool:
    """Return True if this file lives in a test/mock/bench directory or is a test file."""
    norm = "/" + path.as_posix().lower() + "/"
    if any(frag in norm for frag in _SKIP_PATH_FRAGMENTS):
        return True
    name = path.name.lower()
    if name in _SKIP_EXACT_NAMES:
        return True
    return name.endswith(_SKIP_NAME_SUFFIXES) or any(name.startswith(p) for p in _SKIP_NAME_PREFIXES)


# ---------------------------------------------------------------------------
# raw_value validity check
# ---------------------------------------------------------------------------
_VALID_NUM_RE = re.compile(r"^[+-]?[\d][\d_]*(?:\.[\d_]+)?(?:[eE][+-]?[\d]+)?%?$")
# Known value expressions that value_resolver.py can parse — keep raw_value for these
_RESOLVABLE_EXPR_RE = re.compile(
    r"^(?:Perbill|Permill|Percent)::from_(?:percent|parts|perthousand)\s*\([\d_]+\)"
    r"|^Const(?:U8|U16|U32|U64|U128)<\{?[\d_]+\}?>"
    r"|^prod_or_fast!\s*\(\s*[\d_]+"
)


def is_valid_raw_value(value: str | None) -> bool:
    """
    Return True when value is a plain numeric literal OR a known resolvable
    expression (Perbill/Permill/ConstU*, prod_or_fast!).

    Rejects: byte slices b"...", hex macros hex!(...), struct literals {..},
             arbitrary type paths, arithmetic expressions.
    """
    if value is None:
        return False
    v = value.strip()
    for prefix in ('b"', "b'", 'hex!(', 'vec![', '"', "'"):
        if v.startswith(prefix):
            return False
    if _VALID_NUM_RE.match(v):
        return True
    if _RESOLVABLE_EXPR_RE.match(v):
        return True
    return False


# ---------------------------------------------------------------------------
# Tree-sitter import — graceful fallback if not installed
# ---------------------------------------------------------------------------
try:
    import tree_sitter_go as ts_go
    import tree_sitter_rust as ts_rust
    from tree_sitter import Language, Parser

    GO_LANGUAGE = Language(ts_go.language())
    RUST_LANGUAGE = Language(ts_rust.language())
    TREE_SITTER_OK = True
except ImportError:
    TREE_SITTER_OK = False
    print("[path_a] WARNING: tree-sitter not installed — falling back to regex extraction")


# ---------------------------------------------------------------------------
# Regex helpers — symbol name and raw value extraction
# ---------------------------------------------------------------------------

def _parse_rust_symbol(line: str) -> str:
    """
    Extract the identifier name from a Rust declaration line.
    Examples:
        pub const MaxNominators: u32 = 256;     → MaxNominators
        impl Get<u64> for DefaultNonceProvider   → DefaultNonceProvider
        fn get() -> u32 { 1000 }                → get
    """
    # pub const NAME: TYPE = ...
    m = re.search(r"pub\s+const\s+(\w+)", line)
    if m:
        return m.group(1)
    # impl Get<TYPE> for NAME
    m = re.search(r"\bfor\s+(\w+)", line)
    if m:
        return m.group(1)
    # fn NAME(
    m = re.search(r"\bfn\s+(\w+)", line)
    if m:
        return m.group(1)
    # type NAME =
    m = re.search(r"\btype\s+(\w+)", line)
    if m:
        return m.group(1)
    # Fallback: first PascalCase or SCREAMING_SNAKE word
    m = re.search(r"\b([A-Z][A-Za-z0-9_]+|[A-Z_]{2,})\b", line)
    if m:
        return m.group(1)
    return line.strip()[:60]


def _parse_rust_value(line: str) -> str | None:
    """
    Extract the assigned value from a Rust const declaration line.
    Example: pub const FOO: u32 = 42;  → "42"
    """
    m = re.search(r"=\s*(.+?)(?:\s*;)?\s*$", line.strip())
    if m:
        val = m.group(1).strip().rstrip(";").strip()
        # Skip if value is just a type or trait bound
        if val and not val.startswith("impl") and not val.startswith("dyn"):
            return val
    return None


def _parse_go_symbol(line: str) -> str:
    """
    Extract the identifier name from a Go declaration line.
    Examples:
        func DefaultMaxValidators() uint32 { ... }   → DefaultMaxValidators
        var SlashFraction = sdk.NewDecWithPrec(5, 2) → SlashFraction
    """
    m = re.search(r"\bfunc\s+(\w+)", line)
    if m:
        return m.group(1)
    m = re.search(r"\bvar\s+(\w+)", line)
    if m:
        return m.group(1)
    m = re.search(r"\bconst\s+(\w+)", line)
    if m:
        return m.group(1)
    m = re.search(r"\b([A-Z][A-Za-z0-9]+)\b", line)
    if m:
        return m.group(1)
    return line.strip()[:60]


def _parse_go_value(line: str) -> str | None:
    """Extract the return or assigned value from a Go line."""
    # return sdk.NewDecWithPrec(5, 2)
    m = re.search(r"\breturn\s+(.+)", line)
    if m:
        return m.group(1).strip()
    # var Foo = sdk.NewInt(1000000)
    m = re.search(r"=\s*(.+)", line)
    if m:
        return m.group(1).strip()
    return None


# ---------------------------------------------------------------------------
# Regex fallback extractors (used when Tree-sitter is unavailable)
# ---------------------------------------------------------------------------

def _regex_extract_go(src: str, file_path: Path, patterns: list[dict]) -> list[dict]:
    """Extract Go symbols using regex when Tree-sitter is unavailable."""
    hits = []
    lines = src.splitlines()
    for i, line in enumerate(lines, start=1):
        stripped = line.strip()
        for pat in patterns:
            if pat["value"] in line:
                hits.append({
                    "raw_line": stripped,
                    "line": i,
                    "file": str(file_path),
                    "pattern_id": pat["id"],
                    "lineage": pat["lineage"],
                    "symbol": _parse_go_symbol(stripped),
                    "raw_value": _parse_go_value(stripped),
                })
                break  # one pattern match per line
    return hits


def _regex_extract_rust(src: str, file_path: Path, patterns: list[dict]) -> list[dict]:
    """Extract Rust symbols using regex when Tree-sitter is unavailable."""
    hits = []
    lines = src.splitlines()
    for i, line in enumerate(lines, start=1):
        stripped = line.strip()
        for pat in patterns:
            if pat["value"] in line:
                hits.append({
                    "raw_line": stripped,
                    "line": i,
                    "file": str(file_path),
                    "pattern_id": pat["id"],
                    "lineage": pat["lineage"],
                    "symbol": _parse_rust_symbol(stripped),
                    "raw_value": _parse_rust_value(stripped),
                })
                break  # one pattern match per line
    return hits


# ---------------------------------------------------------------------------
# Tree-sitter extractors
# ---------------------------------------------------------------------------

def _ts_extract_go(src: str, file_path: Path, patterns: list[dict]) -> list[dict]:
    """Walk Go AST to find function declarations matching pattern prefixes."""
    parser = Parser(GO_LANGUAGE)
    tree = parser.parse(src.encode("utf-8"))
    hits = []

    # Build quick lookup: pattern value → pattern dict
    prefix_pats      = [p for p in patterns if p["type"] == "func_name_prefix"]
    call_pats        = [p for p in patterns if p["type"] == "func_call"]
    method_pats      = [p for p in patterns if p["type"] == "method_call"]
    param_key_pats   = [p for p in patterns if p["type"] == "param_key"]
    const_prefix_pats = [p for p in patterns if p["type"] == "const_prefix"]

    def walk(node):
        # const DefaultXxx = value  (Cosmos SDK compile-time constants)
        if node.type == "const_spec" and const_prefix_pats:
            spec_text = node.text.decode("utf-8")
            # The first named child is the identifier (name)
            id_node = next(
                (c for c in node.named_children if c.type == "identifier"),
                None,
            )
            if id_node is None and node.named_children:
                id_node = node.named_children[0]
            if id_node:
                fname = id_node.text.decode("utf-8")
                for pat in const_prefix_pats:
                    if fname.startswith(pat["value"]):
                        # Value is the last expression_list child
                        m = re.search(r"=\s*(.+)", spec_text)
                        raw_val = m.group(1).strip() if m else None
                        hits.append({
                            "raw_line": src.splitlines()[node.start_point[0]].strip(),
                            "line": node.start_point[0] + 1,
                            "file": str(file_path),
                            "pattern_id": pat["id"],
                            "lineage": pat["lineage"],
                            "symbol": fname,
                            "raw_value": raw_val,
                            "needs_extraction": False,
                        })
                        break  # one match per const_spec

        # Function declarations: func DefaultXxx() ...
        if node.type == "function_declaration":
            name_node = node.child_by_field_name("name")
            if name_node:
                fname = name_node.text.decode("utf-8")
                for pat in prefix_pats:
                    if fname.startswith(pat["value"]):
                        func_line = name_node.start_point[0]
                        # DefaultParams() → expand struct literal fields as individual hits
                        if fname == "DefaultParams":
                            expanded = _go_expand_default_params(node, src, file_path, func_line, pat)
                            hits.extend(expanded)
                        else:
                            raw_value = _go_extract_return_value(node, src)
                            hits.append({
                                "raw_line": src.splitlines()[func_line].strip(),
                                "line": func_line + 1,
                                "file": str(file_path),
                                "pattern_id": pat["id"],
                                "lineage": pat["lineage"],
                                "symbol": fname,
                                "raw_value": raw_value,
                            })

        # Method declarations: func (p *Params) ParamSetPairs() ...
        if node.type == "method_declaration" and method_pats:
            name_node = node.child_by_field_name("name")
            if name_node:
                mname = name_node.text.decode("utf-8")
                for pat in method_pats:
                    if mname == pat["value"] or mname.startswith(pat["value"]):
                        raw_value = _go_extract_return_value(node, src)
                        hits.append({
                            "raw_line": src.splitlines()[name_node.start_point[0]].strip(),
                            "line": name_node.start_point[0] + 1,
                            "file": str(file_path),
                            "pattern_id": pat["id"],
                            "lineage": pat["lineage"],
                            "symbol": mname,
                            "raw_value": raw_value,
                        })

        # Function calls: sdk.NewDecWithPrec(...)
        if node.type == "call_expression":
            func_node = node.child_by_field_name("function")
            if func_node:
                call_text = func_node.text.decode("utf-8")
                for pat in call_pats:
                    if pat["value"] in call_text:
                        hits.append({
                            "raw_line": src.splitlines()[node.start_point[0]].strip(),
                            "line": node.start_point[0] + 1,
                            "file": str(file_path),
                            "pattern_id": pat["id"],
                            "lineage": pat["lineage"],
                            "symbol": call_text,
                            "raw_value": node.text.decode("utf-8"),
                        })

        # Var specs: KeyXxx = []byte("Xxx")  — GOVERNANCE_DYNAMIC param store keys
        if node.type == "var_spec" and param_key_pats:
            spec_text = node.text.decode("utf-8")
            for pat in param_key_pats:
                if pat["value"] in spec_text:
                    raw_line = src.splitlines()[node.start_point[0]].strip()
                    hits.append({
                        "raw_line": raw_line,
                        "line": node.start_point[0] + 1,
                        "file": str(file_path),
                        "pattern_id": pat["id"],
                        "lineage": pat["lineage"],
                        "symbol": _parse_go_symbol(raw_line),
                        "raw_value": None,      # key declaration — value comes from on-chain query
                        "needs_extraction": False,
                    })
                    break  # one pattern match per var_spec

        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return hits


_GO_INT_RE = re.compile(r"^\d[\d_]*$")
_GO_FLOAT_RE = re.compile(r"^\d[\d_]*\.\d+$")
# Cosmos SDK time duration: N * time.Hour / time.Minute etc.
_GO_TIME_HOURS_RE = re.compile(r"(\d+)\s*\*\s*time\.Hour")


def _go_expand_default_params(
    func_node, src: str, file_path: Path, func_line: int, pat: dict
) -> list[dict]:
    """
    Expand DefaultParams() return struct literal into one hit per numeric field.

    Handles:
        MaxValidators:     100,
        UnbondingTime:     time.Duration(21) * 24 * time.Hour,
        MaxEntries:        DefaultMaxEntries,   # reference → needs_extraction
    """
    body = func_node.child_by_field_name("body")
    if not body:
        return []
    body_text = body.text.decode("utf-8")
    src_lines = src.splitlines()
    body_start_line = func_node.start_point[0]

    hits = []
    # Match `FieldName: value,` lines inside the struct literal
    field_re = re.compile(r"^\s*([A-Z]\w+)\s*:\s*(.+?),?\s*$")
    for i, line in enumerate(body_text.splitlines()):
        fm = field_re.match(line)
        if not fm:
            continue
        field_name = fm.group(1)
        field_val = fm.group(2).strip().rstrip(",")

        raw_val: str | None = None
        needs_ext = False

        if _GO_INT_RE.match(field_val) or _GO_FLOAT_RE.match(field_val):
            raw_val = field_val.replace("_", "")
        else:
            # time.Hour multiplication → convert to hours as integer string
            th = _GO_TIME_HOURS_RE.search(field_val)
            if th:
                raw_val = th.group(1)
            else:
                needs_ext = True

        abs_line = body_start_line + i + 1
        raw_src_line = src_lines[abs_line - 1].strip() if abs_line <= len(src_lines) else line.strip()
        hits.append({
            "raw_line": raw_src_line,
            "line": abs_line,
            "file": str(file_path),
            "pattern_id": pat["id"],
            "lineage": pat["lineage"],
            "symbol": field_name,
            "raw_value": raw_val,
            "needs_extraction": needs_ext,
        })
    return hits


def _go_extract_return_value(func_node, src: str) -> str | None:
    """Pull the literal from a single-return Go function body."""
    body = func_node.child_by_field_name("body")
    if not body:
        return None
    body_text = body.text.decode("utf-8")
    m = re.search(r"return\s+(.+)", body_text)
    return m.group(1).strip() if m else None


def _rust_extract_get_value(impl_text: str) -> str | None:
    """Extract the return value from a Get<T> trait impl's fn get() body.

    Handles both:
        fn get() -> u32 { 1000 }
        fn get() -> u32 { return 1000; }
    """
    m = re.search(r"fn\s+get\s*\(\s*\)\s*->[^{]+\{([^}]+)\}", impl_text)
    if not m:
        return None
    body = m.group(1).strip()
    # Strip optional 'return' keyword and trailing semicolon
    body = re.sub(r"^\s*return\s+", "", body).rstrip(";").strip()
    return body if body else None


_PROD_OR_FAST_RE = re.compile(r"prod_or_fast!\s*\(\s*(\d[\d_]*)")

# Substrate time-unit constants (at 6s block time, Polkadot mainnet)
_SUBSTRATE_TIME_UNITS: dict[str, int] = {
    "MINUTES": 10,          # 60s / 6s per block
    "HOURS":   600,         # 60 * MINUTES
    "DAYS":    14_400,      # 24 * HOURS
    "WEEKS":   100_800,     # 7 * DAYS
}
_TIME_EXPR_RE = re.compile(
    r"^(\d[\d_]*)\s*\*\s*(MINUTES|HOURS|DAYS|WEEKS)$"
)


def _resolve_prod_or_fast(raw_val: str) -> str | None:
    """Extract the production value from prod_or_fast!(prod, fast) → prod."""
    m = _PROD_OR_FAST_RE.search(raw_val)
    return m.group(1).replace("_", "") if m else None


def _resolve_time_expr(raw_val: str) -> str | None:
    """Resolve `N * DAYS/HOURS/MINUTES/WEEKS` to a block-count integer string."""
    m = _TIME_EXPR_RE.match(raw_val.strip())
    if not m:
        return None
    factor = int(m.group(1).replace("_", ""))
    unit = _SUBSTRATE_TIME_UNITS[m.group(2)]
    return str(factor * unit)


def _expand_parameter_types(body_text: str, file_path: Path, line_no: int, pat: dict) -> list[dict]:
    """
    Expand a parameter_types! macro body into one hit per entry.

    Handles both syntaxes:
      pub const NAME: TYPE = VALUE;   (const form)
      pub NAME: TYPE = VALUE;         (parameter_types! form — no 'const' keyword)
    Falls back to a single placeholder hit if no individual constants are found.
    """
    hits = []
    for i, line in enumerate(body_text.splitlines()):
        m = re.match(r"\s*pub\s+(?:const\s+)?(\w+)\s*:[\w<>\[\]',\s]+\s*=\s*(.+?)\s*;", line)
        if m:
            name, raw_val = m.group(1), m.group(2).strip()
            if not is_valid_raw_value(raw_val):
                resolved = _resolve_prod_or_fast(raw_val) or _resolve_time_expr(raw_val)
                if resolved:
                    raw_val = resolved
            hits.append({
                "raw_line": line.strip(),
                "line": line_no + i,
                "file": str(file_path),
                "pattern_id": pat["id"],
                "lineage": pat["lineage"],
                "symbol": name,
                "raw_value": raw_val if is_valid_raw_value(raw_val) else None,
                "needs_extraction": not is_valid_raw_value(raw_val),
            })
    if not hits:
        hits.append({
            "raw_line": body_text.splitlines()[0].strip() if body_text.strip() else "",
            "line": line_no,
            "file": str(file_path),
            "pattern_id": pat["id"],
            "lineage": pat["lineage"],
            "symbol": "parameter_types",
            "raw_value": None,
            "needs_extraction": True,
        })
    return hits


def _ts_extract_rust(src: str, file_path: Path, patterns: list[dict]) -> list[dict]:
    """Walk Rust AST to find pallet constants and parameter_types! macros."""
    parser = Parser(RUST_LANGUAGE)
    tree = parser.parse(src.encode("utf-8"))
    hits = []
    lines = src.splitlines()

    attr_pats             = [p for p in patterns if p["type"] == "attribute"]
    macro_pats            = [p for p in patterns if p["type"] == "macro"]
    const_pats            = [p for p in patterns if p["type"] == "const_decl"]
    trait_impl_pats       = [p for p in patterns if p["type"] == "trait_impl"]
    storage_attr_pats     = [p for p in patterns if p["type"] == "storage_attr"]
    runtime_config_pats   = [p for p in patterns if p["type"] == "runtime_config_impl"]

    def walk(node):
        # #[pallet::constant] and #[pallet::storage] attribute items
        if node.type in ("attribute_item", "inner_attribute_item"):
            attr_text = node.text.decode("utf-8")
            for pat in attr_pats + storage_attr_pats:
                # Use word-boundary match to avoid pallet::storage matching pallet::storage_version
                stripped = pat["value"].strip("#[]").rstrip("!")
                if not re.search(re.escape(stripped) + r"[\]\(]", attr_text):
                    continue
                attr_line_idx = node.start_point[0]
                # Resolve the actual type/constant name from the NEXT line
                symbol_name = None
                if attr_line_idx + 1 < len(lines):
                    next_line = lines[attr_line_idx + 1].strip()
                    m = re.search(r"\bpub\s+type\s+(\w+)", next_line) or \
                        re.search(r"\btype\s+(\w+)", next_line) or \
                        re.search(r"\bpub\s+const\s+(\w+)", next_line)
                    if m:
                        symbol_name = m.group(1)
                hits.append({
                    "raw_line": lines[attr_line_idx].strip(),
                    "line": attr_line_idx + 1,
                    "file": str(file_path),
                    "pattern_id": pat["id"],
                    "lineage": pat["lineage"],
                    "symbol": symbol_name or attr_text.strip(),
                    "raw_value": None,
                    "needs_extraction": True,
                })

        # parameter_types! { ... } macro invocations — expand into individual consts
        if node.type == "macro_invocation":
            macro_name = node.child_by_field_name("macro")
            if macro_name:
                mname = macro_name.text.decode("utf-8")
                for pat in macro_pats:
                    if pat["value"].rstrip("!") in mname:
                        body_text = node.text.decode("utf-8")
                        line_no = node.start_point[0] + 1
                        expanded = _expand_parameter_types(body_text, file_path, line_no, pat)
                        hits.extend(expanded)

        # pub const FOO: u32 = 42;
        if node.type == "const_item":
            const_text = node.text.decode("utf-8")
            for pat in const_pats:
                if pat["value"] in const_text:
                    name_node = node.child_by_field_name("name")
                    value_node = node.child_by_field_name("value")
                    raw_val = value_node.text.decode("utf-8") if value_node else None
                    if raw_val and not is_valid_raw_value(raw_val):
                        resolved = _resolve_prod_or_fast(raw_val) or _resolve_time_expr(raw_val)
                        if resolved:
                            raw_val = resolved
                    hits.append({
                        "raw_line": lines[node.start_point[0]].strip(),
                        "line": node.start_point[0] + 1,
                        "file": str(file_path),
                        "pattern_id": pat["id"],
                        "lineage": pat["lineage"],
                        "symbol": name_node.text.decode("utf-8") if name_node else "",
                        "raw_value": raw_val if is_valid_raw_value(raw_val) else None,
                        "needs_extraction": not is_valid_raw_value(raw_val),
                    })

        # impl Get<T> for TypeName { fn get() -> T { value } }
        if node.type == "impl_item" and trait_impl_pats:
            impl_text = node.text.decode("utf-8")
            for pat in trait_impl_pats:
                if pat["value"] in impl_text:
                    raw_line = lines[node.start_point[0]].strip()
                    # Extract the concrete type name from "for TypeName"
                    m = re.search(r"\bfor\s+(\w+)", impl_text)
                    type_name = m.group(1) if m else _parse_rust_symbol(raw_line)
                    hits.append({
                        "raw_line": raw_line,
                        "line": node.start_point[0] + 1,
                        "file": str(file_path),
                        "pattern_id": pat["id"],
                        "lineage": pat["lineage"],
                        "symbol": type_name,
                        "raw_value": _rust_extract_get_value(impl_text),
                    })
                    break  # one pattern match per impl_item

        # impl Pallet::Config for Runtime { type Param = ConstU32<N>; }
        # Substrate runtime configuration — actual parameter values live here,
        # NOT in pallet code. This is the canonical source for BondingDuration,
        # SessionsPerEra, MaxNominators, etc.
        if node.type == "impl_item" and runtime_config_pats:
            impl_text = node.text.decode("utf-8")
            # Match blocks like: impl staking::Config for Runtime { ... }
            if re.search(r"\bConfig\b.*?\bfor\s+Runtime\b", impl_text, re.DOTALL) or \
               re.search(r"impl\s+\w+(?:::\w+)*\s+for\s+Runtime\b", impl_text):
                impl_start_line = node.start_point[0]
                # Extract individual type assignments inside the impl block
                for i, impl_line in enumerate(impl_text.splitlines()):
                    # type BondingDuration = ConstU32<28>;
                    # type MaxNominators = ConstU32<16>;
                    m = re.match(r"\s*type\s+(\w+)\s*=\s*(.+?)\s*;", impl_line)
                    if not m:
                        continue
                    type_name = m.group(1)
                    type_value = m.group(2).strip()
                    # Extract numeric value from ConstU8/U16/U32/U64/U128<N> (with optional path prefix)
                    const_m = re.search(r"ConstU(?:8|16|32|64|128)<\{?(\d[\d_]*)\}?>", type_value)
                    if const_m:
                        raw_val = const_m.group(1).replace("_", "")
                        type_ref = None
                    else:
                        # prod_or_fast!(production_val, fast_val)
                        prod_resolved = _resolve_prod_or_fast(type_value)
                        if prod_resolved:
                            raw_val = prod_resolved
                            type_ref = None
                        else:
                            # Bare numeric literal
                            num_m = re.fullmatch(r"[\d_]+", type_value.replace("_", ""))
                            raw_val = type_value if num_m else None
                            # Plain identifier reference (type X = SomeName) — save for two-pass
                            type_ref = (
                                type_value
                                if raw_val is None and re.match(r"^[A-Za-z_]\w*$", type_value)
                                else None
                            )
                    pat = runtime_config_pats[0]
                    h = {
                        "raw_line": impl_line.strip(),
                        "line": impl_start_line + i + 1,
                        "file": str(file_path),
                        "pattern_id": pat["id"],
                        "lineage": pat["lineage"],
                        "symbol": type_name,
                        "raw_value": raw_val,
                        "needs_extraction": raw_val is None,
                    }
                    if type_ref:
                        h["_type_ref"] = type_ref
                    hits.append(h)

        for child in node.children:
            walk(child)

    walk(tree.root_node)

    # Two-pass resolution: runtime_config hits where type is a same-file const reference.
    # e.g. `type BondingDuration = BondingDuration;` → look up pub const BondingDuration = 2.
    if runtime_config_pats:
        const_vals: dict[str, str] = {}
        for h in hits:
            if h.get("pattern_id") in ("const_decl", "get_impl", "parameter_types") \
                    and h.get("raw_value") is not None and h.get("symbol"):
                const_vals[h["symbol"]] = h["raw_value"]
        for h in hits:
            if h.get("pattern_id") == "runtime_config" and h.get("raw_value") is None:
                ref = h.pop("_type_ref", None)
                if ref and ref in const_vals:
                    h["raw_value"] = const_vals[ref]
                    h["needs_extraction"] = False
            else:
                h.pop("_type_ref", None)

    return hits


# ---------------------------------------------------------------------------
# Usage context inference
# ---------------------------------------------------------------------------

def _infer_usage_context(symbol: str, surrounding_lines: list[str]) -> str:
    """
    Infer how a symbol is used from ±2 lines around its reference.
    Returns one of: multiplicative_factor | threshold_check | state_read |
                    state_write | function_param | definition_only
    """
    text = "\n".join(surrounding_lines)
    s = re.escape(symbol)

    # 1. Multiplicative factor
    if re.search(rf"\b{s}\b\s*[*]|[*]\s*\b{s}\b", text):
        return "multiplicative_factor"
    # 2. Threshold / condition comparison
    if re.search(
        rf"(?:if|while|assert|ensure|require)[^\n]*\b{s}\b|\b{s}\b\s*(?:>=?|<=?|==|!=)", text
    ):
        return "threshold_check"
    # 3. Storage write (Substrate: insert/put/mutate/try_mutate)
    if re.search(rf"(?:insert|put|mutate|try_mutate)\s*\([^)]*\b{s}\b", text):
        return "state_write"
    # 4. Storage read (SomeStorage::get() or <T as Trait>::get())
    if re.search(
        rf"\b{s}\b\s*::\s*(?:get|iter|contains)|<[^>]*{s}[^>]*>::\s*(?:get|iter)", text
    ):
        return "state_read"
    # 5. Cosmos SDK Go: k.SetXxx(ctx, ...) or k.GetXxx(ctx, ...)
    if re.search(rf"k\.Set[A-Z][^(]*\([^)]*\b{s}\b", text):
        return "state_write"
    if re.search(rf"k\.Get[A-Z][^(]*\([^)]*\b{s}\b", text):
        return "state_read"
    # 6. Function argument
    if re.search(rf"\b\w+\s*\([^)]*\b{s}\b", text):
        return "function_param"
    return "definition_only"


def _enrich_symbol_usage(
    symbol_name: str,
    def_line: int,
    file_rel: str,
    repo_dir: Path,
    framework: str,
    file_content_cache: dict,
    file_graph_cache: dict,
) -> tuple[list[dict], list[dict], list[str]]:
    """
    For a matched symbol, find usage_facts, call_edges, and used_in_functions
    by scanning the source file and reference graph.

    Returns (usage_facts, call_edges, used_in_functions).
    Falls back to definition_only if the file cannot be read.
    """
    default_usage = [{"function": None, "context": "definition_only", "line": def_line}]

    if not file_rel:
        return default_usage, [], []

    abs_path = repo_dir / file_rel
    if not abs_path.exists():
        return default_usage, [], []

    # Read file (cached)
    key = str(abs_path)
    if key not in file_content_cache:
        try:
            file_content_cache[key] = abs_path.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines()
        except OSError:
            file_content_cache[key] = []
    src_lines = file_content_cache[key]
    if not src_lines:
        return default_usage, [], []

    # Build file graph (cached)
    if key not in file_graph_cache:
        try:
            from reference_graph import build_file_graph
            file_graph_cache[key] = build_file_graph(abs_path, framework)
        except Exception:
            file_graph_cache[key] = {"functions": {}, "constants": {}, "imports": {}}
    graph = file_graph_cache[key]

    # Sort functions by start line for enclosing-function lookup
    fn_starts = sorted(
        (fn_info.get("line", 0), fn_name)
        for fn_name, fn_info in graph["functions"].items()
    )

    def _enclosing_fn(line_no: int) -> str | None:
        result = None
        for start, name in fn_starts:
            if start <= line_no:
                result = name
        return result

    # Find all reference lines (lines containing the symbol, not definition)
    try:
        sym_re = re.compile(rf"\b{re.escape(symbol_name)}\b")
    except re.error:
        return default_usage, [], []

    reference_lines: list[int] = []
    for i, line in enumerate(src_lines, start=1):
        if i == def_line:
            continue
        if sym_re.search(line):
            reference_lines.append(i)

    usage_facts: list[dict] = []
    seen_fns: set[str | None] = set()

    for ref_line in reference_lines:
        fn_name = _enclosing_fn(ref_line)
        key_fn = fn_name  # None is valid (top-level references)
        if key_fn in seen_fns:
            continue
        seen_fns.add(key_fn)
        surrounding = src_lines[max(0, ref_line - 3) : ref_line + 2]
        context = _infer_usage_context(symbol_name, surrounding)
        usage_facts.append({"function": fn_name, "context": context, "line": ref_line})

    if not usage_facts:
        usage_facts = default_usage

    # Derive used_in_functions (non-None only)
    used_in_functions = [f["function"] for f in usage_facts if f.get("function")]

    # Build call_edges from functions that reference the symbol
    call_edges: list[dict] = []
    seen_edges: set[tuple] = set()
    for fn_name in used_in_functions:
        fn_info = graph["functions"].get(fn_name, {})
        for callee in fn_info.get("calls", []):
            edge_key = (fn_name, callee)
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                call_edges.append({
                    "caller": fn_name,
                    "callee": callee,
                    "file": file_rel,
                })

    return usage_facts, call_edges, used_in_functions


# ---------------------------------------------------------------------------
# Mechanism → hit matching
# ---------------------------------------------------------------------------

def _expand_keywords(raw: list[str]) -> list[str]:
    """
    Expand a list of raw strings into all naming convention variants used in code.

    Transformations applied per phrase:
    - Split on spaces and underscores into individual words
    - Each word: lowercase, Capitalized
    - Multi-word phrases: PascalCase, camelCase, SCREAMING_SNAKE, snake_case
    - Single words: PascalCase, UPPER, camelCase (if snake_case input)

    This allows keyword matching against code symbols even when docs contain
    only plain English phrases with no explicit code identifiers.
    """
    result: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        t = term.strip()
        if t and len(t) > 1 and t not in seen:
            seen.add(t)
            result.append(t)

    for phrase in raw:
        if not phrase:
            continue

        add(phrase)  # keep original

        words = re.split(r"[\s_]+", phrase)
        words = [w for w in words if w and len(w) > 1]
        if not words:
            continue

        for w in words:
            add(w.lower())
            add(w.capitalize())

        if len(words) > 1:
            add("".join(w.capitalize() for w in words))                          # PascalCase
            add(words[0].lower() + "".join(w.capitalize() for w in words[1:]))  # camelCase
            add("_".join(w.upper() for w in words))                              # SCREAMING_SNAKE
            add("_".join(w.lower() for w in words))                              # snake_case
        else:
            add(words[0].upper())
            if "_" in phrase:
                camel = re.sub(r"_([a-z])", lambda m: m.group(1).upper(), phrase)
                add(camel)
                add(camel[0].upper() + camel[1:])  # PascalCase from snake

    return result


def _keywords_from_mechanism(mech: dict) -> list[str]:
    """
    Derive search keywords from a mechanism record.

    Collects mechanism_name, parameter names, related_code_hint, and semantic_tags,
    then expands each into all naming convention variants (PascalCase, camelCase,
    snake_case, SCREAMING_SNAKE) so that symbols can be found even when docs
    contain only plain English descriptions with no explicit code identifiers.
    """
    raw: list[str] = []
    if mech.get("rule_name"):
        raw.append(mech["rule_name"])
    if mech.get("mechanism_name"):
        raw.append(mech["mechanism_name"])
    if mech.get("claim_text"):
        raw.append(mech["claim_text"])
    for param in mech.get("parameters", []):
        if param.get("name"):
            raw.append(param["name"])
    for term in mech.get("doc_seed_terms", []):
        raw.append(term)
    for hint in mech.get("related_code_hint", []):
        raw.append(hint)
    for tag in mech.get("semantic_tags", []):
        raw.append(tag)
    return _expand_keywords(raw)


_CARRY_FIELDS = (
    "claim_id",
    "mechanism_id",
    "claim_origin",
    "mechanism_origin",
    "blockchain_name",
    "claim_scope",
    "claim_text",
    "claim_subject",
    "claim_relation",
    "claim_object_text",
    "value_type",
    "claim_shape",
    "mutability_hint",
    "comparison_mode",
    "doc_seed_terms",
    "expected_symbol_kinds",
    "expected_value_shape",
    "description",
    "parameter_type",
    "expected_range",
    "governance_changeable",
)


def _carry_rule_fields(record: dict, mech: dict) -> dict:
    for field in _CARRY_FIELDS:
        if field in mech and field not in record:
            record[field] = mech[field]
    return record


def _score_hit(hit: dict, keywords: list[str]) -> int:
    """
    Score a hit by how closely the SYMBOL NAME matches mechanism keywords.
    Returns 0 if no match (exclude). Higher = better.

    +3 per compound keyword (len > 5) found in symbol name — specific match
    +1 per short keyword (len <= 5) found in symbol name — generic match

    raw_line is intentionally NOT checked to prevent false positives where an
    unrelated constant happens to appear near a comment mentioning a keyword.
    """
    symbol = hit.get("symbol", "").lower()
    score = 0
    for kw in keywords:
        if kw.lower() in symbol:
            score += 3 if len(kw) > 5 else 1
    return score


def _match_param_for_hit(hit: dict, mech: dict) -> tuple[str, str | None, str]:
    """
    Infer which parameter of `mech` a given AST hit corresponds to.
    Returns (param_name, doc_value, unit). Falls back to ("", None, "other").
    """
    text = (hit.get("symbol", "") + " " + hit.get("raw_line", "")).lower()
    for param in mech.get("parameters", []):
        pname = param.get("name", "")
        if not pname:
            continue
        if pname.lower().replace("_", "") in text.replace("_", ""):
            return pname, param.get("value"), param.get("unit") or "other"
        for hint in param.get("code_hint", []):
            if hint.lower() in text:
                return pname, param.get("value"), param.get("unit") or "other"
    params = mech.get("parameters", [])
    if len(params) == 1:
        return params[0].get("name", ""), params[0].get("value"), params[0].get("unit") or "other"
    return "", None, "other"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def extract_path_a(
    mechanisms: list[dict],
    repo_dir: Path,
    framework: str,
    module2_dir: Path,
) -> tuple[list[dict], list[dict]]:
    """
    Run Path A extraction for cosmos_sdk or substrate.

    Args:
        mechanisms:   List of mechanism records from mechanisms.jsonl.
        repo_dir:     Cloned repository root.
        framework:    'cosmos_sdk' or 'substrate'.
        module2_dir:  module2/ directory (for pattern_registry.json).

    Returns:
        (matched_symbols, all_const_hits)
        matched_symbols: symbol dicts conforming to symbols.jsonl schema.
        all_const_hits:  all raw AST hits across the repo (for const_index).
    """
    # Load pattern registry
    registry_path = module2_dir / "pattern_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    fw_config = registry[framework]
    patterns = fw_config["patterns"]
    extensions = fw_config["source_extensions"]

    # Collect all source files — skip test / mock / bench files
    source_files = [
        f for ext in extensions for f in repo_dir.rglob(f"*{ext}")
        if ".git" not in f.parts and not _is_test_file(f)
    ]
    print(f"[path_a] Scanning {len(source_files)} {framework} source files (test files excluded)")

    # Extract all AST hits across the repo
    all_hits: list[dict] = []
    for src_file in source_files:
        try:
            src = src_file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        if framework == "cosmos_sdk":
            if TREE_SITTER_OK:
                hits = _ts_extract_go(src, src_file, patterns)
            else:
                hits = _regex_extract_go(src, src_file, patterns)
        else:  # substrate
            if TREE_SITTER_OK:
                hits = _ts_extract_rust(src, src_file, patterns)
            else:
                hits = _regex_extract_rust(src, src_file, patterns)

        all_hits.extend(hits)

    print(f"[path_a] Total AST hits: {len(all_hits)}")

    # Caches for usage enrichment (avoid re-reading the same file)
    _file_content_cache: dict[str, list[str]] = {}
    _file_graph_cache: dict[str, dict] = {}

    # Match hits to mechanisms — keep ONE best-scoring hit per (rule_id, param_name)
    symbols: list[dict] = []
    for mech in mechanisms:
        rule_id = mech.get("rule_id", mech.get("mechanism_name", "unknown"))
        rule_name = mech.get("rule_name", mech.get("mechanism_name", rule_id))
        keywords = _keywords_from_mechanism(mech)

        # Score every hit; track highest-scoring hit per parameter
        best_per_param: dict[tuple[str, str], tuple[int, dict, str, str | None, str]] = {}
        for hit in all_hits:
            score = _score_hit(hit, keywords)
            if score == 0:
                continue
            param_name, doc_value, unit = _match_param_for_hit(hit, mech)
            key = (rule_id, param_name)
            if key not in best_per_param or score > best_per_param[key][0]:
                best_per_param[key] = (score, hit, param_name, doc_value, unit)

        # Build doc_ref from the mechanism — traceability back to the source sentence
        doc_ref = {
            "chunk_id":     mech.get("id"),
            "claim_id":     mech.get("claim_id"),
            "mechanism_id": mech.get("mechanism_id", mech.get("id")),
            "source_chunk": mech.get("source_chunk"),
            "evidence_text": mech.get("evidence_text"),
        }

        for (_, p_name), (_, hit, p_name, doc_value, unit) in best_per_param.items():
            sym_name = hit.get("symbol") or hit.get("raw_line", "")
            try:
                file_rel = str(Path(hit["file"]).relative_to(repo_dir))
            except ValueError:
                file_rel = hit.get("file", "")

            # Enrich with usage_facts and call_edges
            usage_facts, call_edges, used_in_fns = _enrich_symbol_usage(
                symbol_name=sym_name,
                def_line=hit.get("line", 0),
                file_rel=file_rel,
                repo_dir=repo_dir,
                framework=framework,
                file_content_cache=_file_content_cache,
                file_graph_cache=_file_graph_cache,
            )

            symbol_record = {
                "symbol_id": f"{file_rel}::{sym_name}",
                "rule_id": rule_id,
                "param_name": p_name,
                # M5-required fields — carried from mechanisms.jsonl, normalised to M5 vocab
                "rule_name": rule_name,
                "rule_type": _norm_rule_type(mech.get("rule_type")),
                "unit": _norm_unit(unit),
                "doc_value": doc_value,
                "symbol": sym_name,
                "framework": framework,
                "file": file_rel,
                "line": hit["line"],
                "raw_value": hit.get("raw_value"),
                "lineage": hit.get("lineage"),
                "confidence": 1.0,
                "label_source": "pattern_registry",
                "training_candidate": False,
                "claim_origin": mech.get("claim_origin", "docs"),
                "mechanism_origin_hint": mech.get("mechanism_origin", mech.get("claim_origin", "docs")),
                "candidate_source": "path_a",
                "needs_extraction": hit.get("needs_extraction", False),
                # Doc reference — traceability from evidence_chain back to source sentence
                "doc_ref": doc_ref,
                # Usage data — for M3 call graph and data flow
                "used_in_functions": used_in_fns,
                "usage_facts": usage_facts,
                "call_edges": call_edges,
                # Claim linkage (populated by docs_enricher in pipeline)
                "linked_claims": [],
                "linked_claim_ids": [],
                "primary_claim_id": mech.get("claim_id"),
                "seed_symbol": None,
                "graph_hops": None,
            }
            symbols.append(_carry_rule_fields(symbol_record, mech))

    # If no match found for a mechanism, add one NOT_FOUND per parameter
    matched_rules = {s["rule_id"] for s in symbols}
    for mech in mechanisms:
        rule_id = mech.get("rule_id", mech.get("mechanism_name", "unknown"))
        rule_name = mech.get("rule_name", mech.get("mechanism_name", rule_id))
        if rule_id not in matched_rules:
            params = mech.get("parameters") or [{}]
            doc_ref = {
                "chunk_id":     mech.get("id"),
                "claim_id":     mech.get("claim_id"),
                "mechanism_id": mech.get("mechanism_id", mech.get("id")),
                "source_chunk": mech.get("source_chunk"),
                "evidence_text": mech.get("evidence_text"),
            }
            for param in params:
                symbol_record = {
                    "symbol_id": None,
                    "rule_id": rule_id,
                    "param_name": param.get("name", ""),
                    # M5-required fields — carried from mechanisms.jsonl, normalised to M5 vocab
                    "rule_name": rule_name,
                    "rule_type": _norm_rule_type(mech.get("rule_type")),
                    "unit": _norm_unit(param.get("unit")),
                    "doc_value": param.get("value"),
                    "symbol": "NOT_FOUND",
                    "framework": framework,
                    "file": None,
                    "line": None,
                    "raw_value": None,
                    "lineage": None,
                    "confidence": 0.0,
                    "label_source": "pattern_registry",
                    "training_candidate": False,
                    "claim_origin": mech.get("claim_origin", "docs"),
                    "mechanism_origin_hint": mech.get("mechanism_origin", mech.get("claim_origin", "docs")),
                    "candidate_source": "path_a",
                    # Doc reference — traceability from evidence_chain back to source sentence
                    "doc_ref": doc_ref,
                    # Usage data defaults
                    "used_in_functions": [],
                    "usage_facts": [{"function": None, "context": "definition_only", "line": None}],
                    "call_edges": [],
                    "linked_claims": [],
                    "linked_claim_ids": [],
                    "primary_claim_id": mech.get("claim_id"),
                    "seed_symbol": None,
                    "graph_hops": None,
                }
                symbols.append(_carry_rule_fields(symbol_record, mech))

    found = sum(1 for s in symbols if s["symbol"] != "NOT_FOUND")
    print(f"[path_a] Matched: {found} / {len(mechanisms)} mechanisms")

    # ------------------------------------------------------------------
    # Code-first discovery — Phase 1 (recall) + Phase 2 (precision)
    # Finds PoS parameters that exist in code but not in documentation.
    # ------------------------------------------------------------------
    try:
        from code_first_extractor import extract_code_first
        from code_first_refiner import refine_code_only_symbols

        # Phase 1: name/value filter on unmatched AST hits
        code_only = extract_code_first(
            all_hits=all_hits,
            matched_symbols=symbols,
            repo_dir=repo_dir,
            framework=framework,
        )
        print(f"[path_a] Code-first Phase 1: {len(code_only)} undocumented candidates")

        # Phase 2: reference graph BFS — boosts confidence, never drops candidates
        code_only = refine_code_only_symbols(
            code_only_candidates=code_only,
            matched_symbols=symbols,
            repo_dir=repo_dir,
            framework=framework,
            max_hops=2,
        )

        graph_confirmed = sum(1 for s in code_only if s.get("structural_relevance"))
        print(
            f"[path_a] Code-first final: {len(code_only)} undocumented symbols "
            f"({graph_confirmed} graph-confirmed)"
        )
        symbols.extend(code_only)

    except Exception as exc:
        print(f"[path_a] WARNING: code-first discovery failed ({exc}) — skipping")

    return symbols, all_hits
