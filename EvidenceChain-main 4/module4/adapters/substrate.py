"""
Substrate RPC adapter using py-substrate-interface.

Works with any Substrate-based chain (Polkadot, Kusama, parachains, etc.).
Handles WebSocket connection and SCALE decoding automatically.

Symbol resolution strategy (two-stage):
  1. Fast path  — look up symbol in substrate_storage_map.json
  2. Auto-discovery — call state_getMetadata() once, scan all pallets for a
     storage item whose name matches the symbol. On success, write the result
     back to substrate_storage_map.json so future runs skip this step.

Requires:  pip install substrate-interface
"""

import json
import time
from pathlib import Path

from .base import BaseAdapter

MAP_PATH = Path(__file__).resolve().parent.parent / "substrate_storage_map.json"
_REGISTRY_PATH = Path(__file__).resolve().parent.parent / "chain_registry.json"


def _load_fallbacks() -> dict[str, list[str]]:
    """Load per-chain fallback URL lists from chain_registry.json."""
    try:
        registry = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
        return {
            name: entry.get("fallback_urls", [])
            for name, entry in registry.items()
            if not name.startswith("_") and entry.get("framework") == "substrate"
        }
    except Exception:
        return {}


_FALLBACK_ENDPOINTS: dict[str, list[str]] = _load_fallbacks()

# Maximum retries for a single query call (network hiccup recovery)
_QUERY_RETRIES = 2
_RETRY_DELAY_S = 1.0


def _load_map() -> dict:
    if MAP_PATH.exists():
        return json.loads(MAP_PATH.read_text(encoding="utf-8"))
    return {}


def _save_map(data: dict) -> None:
    MAP_PATH.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _infer_chain_name(rpc_url: str) -> str | None:
    """Guess chain name from URL for fallback selection."""
    url_lower = rpc_url.lower()
    for name in _FALLBACK_ENDPOINTS:
        if name in url_lower:
            return name
    return None


class SubstrateAdapter(BaseAdapter):
    """
    Adapter for Substrate-based chains.

    Creates one SubstrateInterface (WebSocket) connection on init and reuses
    it for all queries in a pipeline run.  Call close() when done.

    On connection failure, tries fallback endpoints for well-known chains
    (Polkadot, Kusama, Westend, Rococo).
    """

    def __init__(self, rpc_url: str) -> None:
        try:
            from substrateinterface import SubstrateInterface  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "substrate-interface is required for Substrate chains.\n"
                "Install it with:  pip install substrate-interface"
            ) from exc

        self._si = self._connect(rpc_url, SubstrateInterface)
        self._map: dict = _load_map()
        self._metadata_cache: dict | None = None  # lazy-loaded on first miss

    @staticmethod
    def _connect(rpc_url: str, SubstrateInterface):  # type: ignore
        """
        Try the given URL first; on failure try known fallbacks for the chain.
        Raises ConnectionError if all attempts fail.
        """
        urls_to_try = [rpc_url]
        chain_name = _infer_chain_name(rpc_url)
        if chain_name:
            fallbacks = [u for u in _FALLBACK_ENDPOINTS[chain_name] if u != rpc_url]
            urls_to_try.extend(fallbacks)

        last_exc: Exception | None = None
        for url in urls_to_try:
            try:
                print(f"[substrate] Connecting to {url} ...")
                si = SubstrateInterface(url=url)
                # Quick sanity-check — fetch the chain name
                chain = si.chain or "unknown"
                print(f"[substrate] Connected  chain={chain!r}  url={url}")
                return si
            except Exception as exc:
                print(f"[substrate] Connection failed for {url}: {exc}")
                last_exc = exc

        raise ConnectionError(
            f"Could not connect to any Substrate endpoint. Tried: {urls_to_try}"
        ) from last_exc

    # ------------------------------------------------------------------
    # BaseAdapter interface
    # ------------------------------------------------------------------

    def resolve(self, symbol: str) -> tuple[str, str] | None:
        """
        Return (pallet, storage_item) for the given symbol.

        Stage 1: state_getMetadata() scan — authoritative live mapping (built once,
                 cached in memory).  On success updates substrate_storage_map.json.
        Stage 2: substrate_storage_map.json fallback for symbols not in live metadata.

        Using live metadata first avoids stale static-map entries that point at old
        pallet names after runtime migrations (e.g. pallet-staking → staking-async).
        """
        # Stage 1 — live metadata (authoritative)
        pallet_storage = self._discover_via_metadata(symbol)
        if pallet_storage:
            pallet, storage = pallet_storage
            if self._map.get(symbol) != {"pallet": pallet, "storage": storage}:
                self._map[symbol] = {"pallet": pallet, "storage": storage}
                _save_map(self._map)
            return pallet, storage

        # Stage 2 — static map fallback
        entry = self._map.get(symbol)
        if entry:
            return entry["pallet"], entry["storage"]

        return None

    def query(self, pallet: str, storage: str) -> str | None:
        """
        Query a Substrate storage item and return its value as a string.

        Retries up to _QUERY_RETRIES times on transient network errors.
        Returns None on permanent failure or when the storage item is unset.
        """
        last_exc: Exception | None = None
        for attempt in range(1 + _QUERY_RETRIES):
            try:
                result = self._si.query(pallet, storage)
                if result is None or result.value is None:
                    return None
                value_str = str(result.value)
                print(
                    f"[substrate] {pallet}.{storage} = {value_str!r}"
                    f"  (type={type(result.value).__name__})"
                )
                return value_str
            except Exception as exc:
                exc_msg = str(exc)
                # Map/DoubleMap/NMap storage — requires a key, not retryable
                if "requires" in exc_msg and "parameters" in exc_msg:
                    print(f"[substrate] SKIP {pallet}.{storage}: map storage (requires key)")
                    return None
                last_exc = exc
                if attempt < _QUERY_RETRIES:
                    print(
                        f"[substrate] Query {pallet}.{storage} attempt {attempt+1} failed: {exc}"
                        f"  — retrying in {_RETRY_DELAY_S}s ..."
                    )
                    time.sleep(_RETRY_DELAY_S)
                else:
                    print(f"[substrate] RPC error {pallet}.{storage}: {exc}")
        return None

    def close(self) -> None:
        try:
            self._si.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _discover_via_metadata(self, symbol: str) -> tuple[str, str] | None:
        """
        Scan chain metadata for a storage item whose name matches symbol.
        Returns (pallet_name, storage_item_name) for plain-value storage only.

        Map/DoubleMap/NMap storage items (kind="map") are excluded — they
        require a key argument and cannot be queried with query(pallet, storage).
        """
        if self._metadata_cache is None:
            self._metadata_cache = self._build_metadata_index()

        entry = self._metadata_cache.get(symbol)
        if entry is None:
            return None
        pallet, storage, kind = entry
        if kind == "map":
            return None  # requires a key argument — skip silently
        return (pallet, storage)

    def _build_metadata_index(self) -> dict[str, tuple[str, str, str]]:
        """
        Build a symbol → (pallet, storage, kind) index from chain metadata.

        kind is "plain" for scalar-value storage (no key needed to query) or
        "map" for Map/DoubleMap/NMap storage (requires a key argument — cannot
        be queried without one).  Map entries are skipped at resolve time so
        they never generate noisy retry logs.
        """
        index: dict[str, tuple[str, str, str]] = {}
        try:
            print("[substrate] Fetching chain metadata for auto-discovery ...")
            metadata = self._si.get_metadata()
            raw = metadata.value
            if isinstance(raw, tuple):
                raw = raw[1]
            v14 = raw.get("V14", {})
            plain_count = map_count = 0
            for pallet in v14.get("pallets", []):
                pallet_name: str = pallet["name"]
                storage_section = pallet.get("storage")
                if not storage_section:
                    continue
                for item in storage_section.get("entries", []):
                    item_name: str = item["name"]
                    item_type = item.get("type", {})
                    kind = "plain" if "Plain" in item_type else "map"
                    if kind == "plain":
                        plain_count += 1
                    else:
                        map_count += 1
                    index[item_name] = (pallet_name, item_name, kind)
            print(
                f"[substrate] Metadata index built: {len(index)} storage items"
                f" (plain={plain_count}, map={map_count})"
            )
        except Exception as exc:
            print(f"[substrate] Failed to build metadata index: {exc}")
        return index
