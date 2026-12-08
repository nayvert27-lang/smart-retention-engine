"""Тонкая обёртка над MLflow: обучение работает как с включённым трекингом (по умолчанию), так и с выключенным (тесты и пробные запуски)."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Dict, Optional

from src.config import MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI


def _flatten(d: Dict, prefix: str = "") -> Dict[str, float]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, (int, float)) and v == v:
            out[key.replace("@", "_at_")] = float(v)
    return out


class Tracker:
    def __init__(self, enabled: bool = True, uri: str = MLFLOW_TRACKING_URI, experiment: str = MLFLOW_EXPERIMENT):
        self.enabled = enabled
        if enabled:
            # MLflow 3.x отказывается от локального файлового хранилища ./mlruns, если явно не разрешить
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
            import mlflow
            self.mlflow = mlflow
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)

    @contextlib.contextmanager
    def run(self, name: str, nested: bool = False, tags: Optional[Dict[str, str]] = None):
        if not self.enabled:
            yield None
            return
        with self.mlflow.start_run(run_name=name, nested=nested, tags=tags) as r:
            yield r

    def params(self, d: Dict) -> None:
        if self.enabled:
            self.mlflow.log_params({k: str(v)[:250] for k, v in d.items()})

    def metrics(self, d: Dict, step: Optional[int] = None) -> None:
        if self.enabled:
            for k, v in _flatten(d).items():
                self.mlflow.log_metric(k.replace(" ", "_"), v, step=step)

    def artifact(self, path: Path, sub: Optional[str] = None) -> None:
        if self.enabled and Path(path).exists():
            if Path(path).is_dir():
                self.mlflow.log_artifacts(str(path), artifact_path=sub)
            else:
                self.mlflow.log_artifact(str(path), artifact_path=sub)
