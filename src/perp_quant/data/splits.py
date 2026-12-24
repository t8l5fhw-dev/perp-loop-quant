"""Immutable chronological stage store with SHA-256 manifests and one-use holdout receipt."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import polars as pl
from pydantic import BaseModel

from perp_quant.data.schema import PerpPanel, validate_perp_dataframe

if TYPE_CHECKING:
    from perp_quant.loop.ledger import TrialLedger

StageName = Literal["discovery", "validation", "holdout"]


class HoldoutAlreadySpentError(RuntimeError):
    """Raised when attempting to open a holdout stage that already has a durable receipt."""


class ManifestIntegrityError(RuntimeError):
    """Raised when stage parquet files fail SHA-256 verification against manifest.json."""


class SplitMetadata(BaseModel):
    filename: str
    sha256: str
    row_count: int
    n_bars: int
    start_ts: int
    end_ts: int


class StageManifest(BaseModel):
    venue: str
    bar_interval: str
    created_at: str
    splits: dict[str, SplitMetadata]
    manifest_hash: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class StageStore:
    """Physically isolated discovery / validation / one-use holdout parquet store."""

    def __init__(self, root_dir: Path | str):
        self.root_dir = Path(root_dir)
        self.manifest_path = self.root_dir / "manifest.json"
        self.receipts_dir = self.root_dir / "receipts"

    @classmethod
    def materialize(
        cls,
        df: pl.DataFrame,
        output_dir: Path | str,
        venue: str,
        bar_interval: str = "4h",
        discovery_frac: float = 0.60,
        validation_frac: float = 0.20,
    ) -> StageStore:
        validate_perp_dataframe(df)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "receipts").mkdir(parents=True, exist_ok=True)

        unique_ts = df.get_column("ts").unique().sort().to_list()
        T = len(unique_ts)
        if T < 30:
            raise ValueError(f"Need at least 30 bars to split into 3 stages, got {T}")

        d_end = int(T * discovery_frac)
        v_end = int(T * (discovery_frac + validation_frac))
        if d_end <= 0 or v_end <= d_end or v_end >= T:
            raise ValueError("Invalid split fractions for dataset length")

        ts_cut_1 = unique_ts[d_end]
        ts_cut_2 = unique_ts[v_end]

        split_dfs: dict[str, pl.DataFrame] = {
            "discovery": df.filter(pl.col("ts") < ts_cut_1).sort(["ts", "symbol"]),
            "validation": df.filter((pl.col("ts") >= ts_cut_1) & (pl.col("ts") < ts_cut_2)).sort(
                ["ts", "symbol"]
            ),
            "holdout": df.filter(pl.col("ts") >= ts_cut_2).sort(["ts", "symbol"]),
        }

        splits_meta: dict[str, SplitMetadata] = {}
        for name, sdf in split_dfs.items():
            fname = f"{name}.parquet"
            fpath = out / fname
            sdf.write_parquet(fpath)
            ts_col = sdf.get_column("ts")
            splits_meta[name] = SplitMetadata(
                filename=fname,
                sha256=_sha256_file(fpath),
                row_count=sdf.height,
                n_bars=ts_col.n_unique(),
                start_ts=int(ts_col.min()),  # type: ignore[arg-type]
                end_ts=int(ts_col.max()),  # type: ignore[arg-type]
            )

        hash_payload = json.dumps(
            {k: v.model_dump() for k, v in sorted(splits_meta.items())},
            sort_keys=True,
            separators=(",", ":"),
        )
        manifest_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()
        manifest = StageManifest(
            venue=venue,
            bar_interval=bar_interval,
            created_at=datetime.now(UTC).isoformat(),
            splits=splits_meta,
            manifest_hash=manifest_hash,
        )
        (out / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return cls(out)

    def load_manifest(self) -> StageManifest:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        return StageManifest.model_validate_json(self.manifest_path.read_text(encoding="utf-8"))

    def verify_integrity(self, stage: StageName | None = None) -> StageManifest:
        manifest = self.load_manifest()
        targets = [stage] if stage else ["discovery", "validation", "holdout"]
        for name in targets:
            meta = manifest.splits[name]
            fpath = self.root_dir / meta.filename
            if not fpath.exists():
                raise ManifestIntegrityError(f"Missing stage parquet: {fpath}")
            actual = _sha256_file(fpath)
            if actual != meta.sha256:
                raise ManifestIntegrityError(
                    f"SHA-256 mismatch for {name}: expected {meta.sha256}, got {actual}"
                )
        return manifest

    def load_stage(self, stage: Literal["discovery", "validation"]) -> PerpPanel:
        """Ordinary worker access: strictly restricted to discovery and validation."""
        if stage not in ("discovery", "validation"):
            raise PermissionError(
                f"load_stage() refuses '{stage}'. Use open_holdout() with a durable receipt."
            )
        manifest = self.verify_integrity(stage)
        df = pl.read_parquet(self.root_dir / manifest.splits[stage].filename)
        return PerpPanel.from_polars(df)

    def load_stage_for_verification(self, stage: StageName) -> PerpPanel:
        """Read-only helper for explicit offline Nautilus parity checks on non-holdout or audited data."""
        manifest = self.verify_integrity(stage)
        df = pl.read_parquet(self.root_dir / manifest.splits[stage].filename)
        return PerpPanel.from_polars(df)

    def holdout_receipt_path(self, campaign_id: str) -> Path:
        return self.receipts_dir / f"holdout_receipt_{campaign_id}.json"

    def is_holdout_spent(self, campaign_id: str) -> bool:
        return self.holdout_receipt_path(campaign_id).exists()

    def open_holdout(
        self,
        campaign_id: str,
        shortlist_hash: str,
        ledger: TrialLedger | None = None,
    ) -> PerpPanel:
        """Open the final holdout EXACTLY ONCE after atomically fsyncing an irreversible receipt."""
        manifest = self.verify_integrity("holdout")
        self.receipts_dir.mkdir(parents=True, exist_ok=True)
        receipt_path = self.holdout_receipt_path(campaign_id)

        receipt: dict[str, Any] = {
            "campaign_id": campaign_id,
            "shortlist_hash": shortlist_hash,
            "holdout_sha256": manifest.splits["holdout"].sha256,
            "manifest_hash": manifest.manifest_hash,
            "opened_at": datetime.now(UTC).isoformat(),
        }

        try:
            # Exclusive atomic creation BEFORE reading holdout.parquet
            with open(receipt_path, "x", encoding="utf-8") as f:
                f.write(json.dumps(receipt, indent=2, sort_keys=True))
                f.flush()
                os.fsync(f.fileno())
        except FileExistsError as exc:
            raise HoldoutAlreadySpentError(
                f"Holdout for campaign '{campaign_id}' was already spent (receipt: {receipt_path})"
            ) from exc

        if ledger is not None:
            ledger.append("HOLDOUT_RECEIPT", receipt)

        df = pl.read_parquet(self.root_dir / manifest.splits["holdout"].filename)
        return PerpPanel.from_polars(df)
