"""
Base adapter interface for on-chain RPC queries.

Every chain-specific adapter must subclass BaseAdapter and implement
resolve() and query(). The pipeline creates one adapter instance per run
and reuses it across all records (important for WebSocket-based adapters).

To add a new chain adapter:
  1. Create adapters/{chain}.py subclassing BaseAdapter
  2. Implement resolve() and query()
  3. Register it in adapters/__init__.py adapter_factory()
"""


class BaseAdapter:
    """Abstract base class for chain RPC adapters."""

    def resolve(self, symbol: str) -> tuple[str, str] | None:
        """
        Map a symbol name to a chain-specific storage key pair.

        For Substrate: returns (pallet_name, storage_item_name)
        For Cosmos SDK: returns (subspace, key)
        For EVM (future): returns (contract_address, storage_slot)

        Returns None if the symbol cannot be resolved — the pipeline
        will set symbol_verified=False for that record.
        """
        raise NotImplementedError

    def query(self, pallet: str, storage: str) -> str | None:
        """
        Execute an RPC call and return the raw value as a string.

        Args:
            pallet:  First element of the tuple returned by resolve()
            storage: Second element of the tuple returned by resolve()

        Returns the value as a string, or None if not found / RPC error.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Release any open connections (WebSocket, HTTP session, etc.)."""
        pass
