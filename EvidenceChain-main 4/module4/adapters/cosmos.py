"""
Cosmos SDK adapter using the LCD REST API.

Works with any Cosmos SDK chain that exposes the standard parameter query
endpoint:  GET /cosmos/params/v1beta1/params?subspace=<s>&key=<k>

Symbol resolution uses cosmos_param_map.json which maps symbol names to
(subspace, key) pairs.  The map ships with common governance parameters for
Cosmos Hub and is compatible with most Cosmos SDK v0.44+ chains.

No external dependencies beyond `requests` (already used in the project).
"""

import json
from pathlib import Path

import requests

from .base import BaseAdapter

MAP_PATH = Path(__file__).resolve().parent.parent / "cosmos_param_map.json"

# Seconds to wait for a single LCD REST call
_REQUEST_TIMEOUT = 30

# Fallback subspace list when cosmos_param_map.json has no _subspaces key
_DEFAULT_SUBSPACES = [
    "staking", "slashing", "gov", "distribution", "mint",
    "crisis", "ibc", "transfer", "evidence",
]

# Cosmos SDK v0.47+ module-specific REST param routes (deprecated x/params no longer populated).
# Each entry: (route_template, response_key_path, param_key_in_response)
# route_template uses {base_url}; response is parsed with _extract_nested(data, key_path).
_MODULE_REST_ROUTES: list[tuple[str, str, str]] = [
    ("/cosmos/staking/v1beta1/params",      "params",         ""),
    ("/cosmos/slashing/v1beta1/params",     "params",         ""),
    ("/cosmos/distribution/v1beta1/params", "params",         ""),
    ("/cosmos/mint/v1beta1/params",         "params",         ""),
    ("/cosmos/gov/v1/params/voting",        "voting_params",  ""),
    ("/cosmos/gov/v1/params/tallying",      "tally_params",   ""),
    ("/cosmos/gov/v1/params/deposit",       "deposit_params", ""),
]

# Canonical key variants to try when searching a module params dict for a symbol.
# e.g. symbol "MaxValidators" → try "max_validators", "MaxValidators", "maxValidators"
def _key_variants(symbol: str) -> list[str]:
    import re as _re
    # CamelCase → snake_case
    snake = _re.sub(r"([A-Z])", r"_\1", symbol).lstrip("_").lower()
    return [symbol, snake, symbol.lower()]


def _load_map() -> dict:
    if MAP_PATH.exists():
        return json.loads(MAP_PATH.read_text(encoding="utf-8"))
    return {}


def _save_map(data: dict) -> None:
    MAP_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


class CosmosAdapter(BaseAdapter):
    """
    Adapter for Cosmos SDK chains.

    Uses the standard LCD (Light Client Daemon) REST endpoint to query
    on-chain module parameters.  The base URL is the rpc_url argument
    passed to the constructor — it should be the LCD HTTP endpoint, e.g.:
        https://rest.cosmos.network  (Cosmos Hub)
        https://lcd.osmosis.zone     (Osmosis)

    symbol → (subspace, key) mapping is loaded from cosmos_param_map.json.
    Unlike the Substrate adapter, there is no auto-discovery fallback
    (Cosmos SDK does not expose a universal metadata endpoint analogous to
    Substrate's state_getMetadata).  Add new entries to cosmos_param_map.json
    manually when unsupported symbols are encountered.
    """

    def __init__(self, rpc_url: str) -> None:
        # Normalise: strip trailing slash
        self._base_url = rpc_url.rstrip("/")
        self._map: dict = _load_map()
        self._session = requests.Session()
        print(f"[cosmos] LCD endpoint: {self._base_url}")

    # ------------------------------------------------------------------
    # BaseAdapter interface
    # ------------------------------------------------------------------

    def resolve(self, symbol: str) -> tuple[str, str] | None:
        """
        Return (subspace, key) for the given symbol.

        Stage 1: cosmos_param_map.json lookup (fast path).
        Stage 2: legacy x/params auto-discovery (SDK ≤ v0.46).
        Stage 3: module-specific REST routes (SDK v0.47+ MsgUpdateParams chains).
        Discovered pairs are cached back to cosmos_param_map.json.
        """
        entry = self._map.get(symbol)
        if entry and not str(symbol).startswith("_"):
            return entry["subspace"], entry["key"]

        # Stage 2: legacy params endpoint
        result = self._discover_via_params_query(symbol)
        if result:
            subspace, key = result
            self._map[symbol] = {"subspace": subspace, "key": key}
            _save_map(self._map)
            print(f"[cosmos] Discovered (legacy) {symbol!r} → subspace={subspace!r} key={key!r}")
            return result

        # Stage 3: module-specific REST (v0.47+ chains)
        result = self._discover_via_module_rest(symbol)
        if result:
            subspace, key = result
            self._map[symbol] = {"subspace": subspace, "key": key}
            _save_map(self._map)
            print(f"[cosmos] Discovered (module REST) {symbol!r} → subspace={subspace!r} key={key!r}")
        return result

    def _discover_via_params_query(self, symbol: str) -> tuple[str, str] | None:
        """
        Probe GET /cosmos/params/v1beta1/params?subspace=S&key=symbol for each
        known subspace.  Returns the first (subspace, key) that responds 200
        with a non-empty value, or None if nothing matches.

        Subspaces are read from cosmos_param_map.json["_subspaces"]; falls back
        to _DEFAULT_SUBSPACES when that key is absent.
        """
        subspaces = self._map.get("_subspaces") or _DEFAULT_SUBSPACES
        url = f"{self._base_url}/cosmos/params/v1beta1/params"
        for subspace in subspaces:
            try:
                resp = self._session.get(
                    url,
                    params={"subspace": subspace, "key": symbol},
                    timeout=_REQUEST_TIMEOUT,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    raw_value = data.get("param", {}).get("value")
                    if raw_value not in (None, "", '""'):
                        return subspace, symbol
            except Exception:
                pass
        return None

    def _discover_via_module_rest(self, symbol: str) -> tuple[str, str] | None:
        """
        Probe module-specific REST param endpoints (Cosmos SDK v0.47+).

        Tries each route in _MODULE_REST_ROUTES, fetches the params dict, and
        checks whether any key in that dict matches the symbol (using CamelCase,
        snake_case, or lowercase variants).  Returns (route_label, matched_key)
        on first hit so the caller can cache and reuse the mapping.
        """
        for route, resp_key, _ in _MODULE_REST_ROUTES:
            url = f"{self._base_url}{route}"
            try:
                resp = self._session.get(url, timeout=_REQUEST_TIMEOUT)
                if resp.status_code != 200:
                    continue
                data = resp.json()
                params_dict = data.get(resp_key, {})
                if not isinstance(params_dict, dict):
                    continue
                for variant in _key_variants(symbol):
                    if variant in params_dict:
                        # Use the route path segment as a pseudo-subspace label
                        subspace = route.split("/")[2]  # e.g. "staking", "gov"
                        return subspace, variant
            except Exception:
                pass
        return None

    # Dispatch table: subspace label → (route, response_params_key)
    # Populated from _MODULE_REST_ROUTES so discovery and query use the same routes.
    _MODULE_QUERY_ROUTES: dict[str, tuple[str, str]] = {
        route.split("/")[2]: (route, resp_key)
        for route, resp_key, _ in _MODULE_REST_ROUTES
        if resp_key  # skip empty-key entries (gov sub-routes handled below)
    }
    # gov sub-routes use path-specific response keys
    _GOV_QUERY_ROUTES: dict[str, tuple[str, str]] = {
        "voting":   ("/cosmos/gov/v1/params/voting",   "voting_params"),
        "tallying": ("/cosmos/gov/v1/params/tallying", "tally_params"),
        "deposit":  ("/cosmos/gov/v1/params/deposit",  "deposit_params"),
    }

    def query(self, subspace: str, key: str) -> str | None:
        """
        Query a Cosmos SDK parameter value.

        For chains on SDK v0.47+ (MsgUpdateParams), routes to module-specific
        REST endpoints (/cosmos/staking/v1beta1/params etc.) first, then falls
        back to the legacy /cosmos/params/v1beta1/params endpoint for older chains.
        """
        # v0.47+ module-specific route (avoids legacy endpoint that 400s)
        route_entry = self.__class__._MODULE_QUERY_ROUTES.get(subspace)
        if route_entry:
            result = self._query_module_route(route_entry[0], route_entry[1], key)
            if result is not None:
                return result
        # gov special sub-routes
        gov_entry = self.__class__._GOV_QUERY_ROUTES.get(subspace)
        if gov_entry:
            result = self._query_module_route(gov_entry[0], gov_entry[1], key)
            if result is not None:
                return result
        # Legacy fallback (SDK ≤ v0.46 or unknown subspace)
        return self._query_legacy(subspace, key)

    def _query_module_route(self, route: str, params_key: str, field_key: str) -> str | None:
        """Query a module-specific REST params endpoint and extract field_key."""
        url = f"{self._base_url}{route}"
        try:
            resp = self._session.get(url, timeout=_REQUEST_TIMEOUT)
            if resp.status_code != 200:
                return None
            data = resp.json()
            params_dict = data.get(params_key, {})
            if not isinstance(params_dict, dict):
                return None
            for variant in _key_variants(field_key):
                if variant in params_dict:
                    return str(params_dict[variant])
        except Exception:
            pass
        return None

    def _query_legacy(self, subspace: str, key: str) -> str | None:
        """Legacy /cosmos/params/v1beta1/params endpoint (SDK ≤ v0.46)."""
        url = f"{self._base_url}/cosmos/params/v1beta1/params"
        params = {"subspace": subspace, "key": key}
        try:
            resp = self._session.get(url, params=params, timeout=_REQUEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            raw_value: str = data["param"]["value"]
            try:
                inner = json.loads(raw_value)
                return str(inner)
            except (json.JSONDecodeError, TypeError):
                return str(raw_value)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 400:
                print(f"[cosmos] Param not found: subspace={subspace!r} key={key!r}")
            else:
                print(f"[cosmos] HTTP error for {subspace}/{key}: {exc}")
            return None
        except Exception as exc:
            print(f"[cosmos] Query failed for {subspace}/{key}: {exc}")
            return None

    def close(self) -> None:
        self._session.close()
