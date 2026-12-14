"""
Adapter factory — selects the right RPC adapter based on the chain framework.

Current coverage:
  substrate   → SubstrateAdapter  (~55% of PoS chains)
  cosmos_sdk  → CosmosAdapter     (+22%)
  unknown     → None, RPC skip    (code_value only)

To add support for a new framework (e.g. EVM):
  1. Create adapters/evm.py subclassing BaseAdapter
     - resolve(): look up symbol in evm_storage_map.json → (contract_address, slot)
     - query():   call eth_getStorageAt or ABI-encoded eth_call via web3.py
  2. Add evm_storage_map.json: {"symbol": {"contract": "0x...", "slot": "0x0"}}
  3. Add a branch here: if framework == "evm": return EvmAdapter(rpc_url)
"""

from .base import BaseAdapter
from .substrate import SubstrateAdapter
from .cosmos import CosmosAdapter


def adapter_factory(framework: str, rpc_url: str) -> BaseAdapter | None:
    """
    Return the appropriate adapter for the given framework, or None if
    the framework is not supported (RPC query will be skipped).

    Args:
        framework: Value of the 'framework' field in extractions.jsonl
                   ("substrate", "cosmos_sdk", or "unknown")
        rpc_url:   WebSocket or HTTP endpoint for the chain node

    Returns:
        A BaseAdapter instance, or None for unsupported frameworks.
    """
    if framework == "substrate":
        return SubstrateAdapter(rpc_url)
    if framework == "cosmos_sdk":
        return CosmosAdapter(rpc_url)
    return None
