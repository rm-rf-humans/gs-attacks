from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from glasssplat.utils.config import save_config


def _jsonable(v: Any) -> Any:
    if hasattr(v, "item") and callable(v.item):
        try:
            return v.item()
        except (ValueError, RuntimeError):
            pass
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    return v


class RunLogger:
    def __init__(self, run_dir: str | Path, cfg: dict | None = None, quiet: bool = False):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.quiet = quiet
        self._t0 = time.time()
        self._log = open(self.dir / "log.jsonl", "a")
        if cfg is not None:
            save_config(cfg, self.dir / "config.yaml")

    def log(self, step: int, **metrics: Any) -> None:
        rec = {"step": step, "time": round(time.time() - self._t0, 2), **_jsonable(metrics)}
        self._log.write(json.dumps(rec) + "\n")
        self._log.flush()
        if not self.quiet:
            body = "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                             for k, v in rec.items() if k != "step")
            print(f"[{self.dir.name}] step {step}  {body}", flush=True)

    def save_json(self, name: str, obj: Any) -> Path:
        path = self.dir / name
        path.write_text(json.dumps(_jsonable(obj), indent=2))
        return path

    def elapsed(self) -> float:
        return time.time() - self._t0

    def close(self) -> None:
        self._log.close()


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(_jsonable(obj), indent=2))


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())
