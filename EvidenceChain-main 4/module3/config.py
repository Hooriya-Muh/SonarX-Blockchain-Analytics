from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MODULE3_DIR = ROOT / "module3"
WORKSPACE = ROOT / "workspace"


@dataclass(frozen=True)
class Module3Paths:
    chain: str

    @property
    def chain_dir(self) -> Path:
        return WORKSPACE / self.chain

    @property
    def docs_dir(self) -> Path:
        return self.chain_dir / "docs"

    @property
    def fallback_output_dir(self) -> Path:
        return self.chain_dir / "codex_outputs"

    @property
    def cache_dir(self) -> Path:
        return self.chain_dir / "cache"

    @property
    def symbols_path(self) -> Path:
        return self.docs_dir / f"{self.chain}_symbols.jsonl"

    @property
    def claims_path(self) -> Path:
        return self.docs_dir / f"{self.chain}_claims.jsonl"

    @property
    def const_index_path(self) -> Path:
        return self.cache_dir / "const_index.json"

    @property
    def evidence_type_predictions_path(self) -> Path:
        return self.cache_dir / "evidence_type_predictions.jsonl"

    @property
    def feature_store_path(self) -> Path:
        return self.cache_dir / "graphcodebert_features.json"

    def artifact_path(self, suffix: str) -> Path:
        filename = f"{self.chain}_{suffix}.jsonl"
        try:
            probe = self.docs_dir / ".codex_write_probe"
            probe.write_text("probe", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return self.docs_dir / filename
        except OSError:
            self.fallback_output_dir.mkdir(parents=True, exist_ok=True)
            return self.fallback_output_dir / filename
