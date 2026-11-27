"""Shared input, output and provenance for the seasonal stages. No computation lives here."""

import json
import platform
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).resolve().parent / "config.toml"
RUNS = REPO_ROOT / "runs"
DERIVED = REPO_ROOT / "data" / "derived"

sys.path.insert(0, str(REPO_ROOT / "figures" / "python"))
import _isw_maps as m  # noqa: E402


def load_config(path=CONFIG):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def sha256(path):
    # gzip containers carry a write-time mtime, so the chain keys on content (as _isw_maps does)
    path = Path(path)
    return m.sha256_of_gz_content(path) if path.suffix == ".gz" else m.sha256_of(path)


def utc_now():
    return datetime.now(timezone.utc)


def stamp(t=None):
    return (t or utc_now()).strftime("%Y%m%dT%H%M%SZ")


def git_head():
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "analysis/seasonal"],
                           capture_output=True, text=True).stdout.strip()
    return r.stdout.strip() + ("+dirty" if dirty else "")


def require(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        sys.exit("refusing, missing input: " + ", ".join(missing))


def write_provenance(path, inputs, counts, t0):
    """Sidecar in the metric,value form the audit gate reads: every input and the config hashed."""
    rows = [("run_utc", t0.isoformat(timespec="seconds")),
            ("elapsed_s", f"{(utc_now() - t0).total_seconds():.1f}"),
            ("git", git_head()),
            ("config", CONFIG.name), ("config_sha256", sha256(CONFIG))]
    for name, p in inputs.items():
        rows += [(f"input_{name}", Path(p).name), (f"input_{name}_sha256", sha256(p))]
    rows += [(k, v) for k, v in counts.items()]
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(path, index=False)


def write_manifest(run_dir, inputs):
    man = {"created_utc": utc_now().isoformat(timespec="seconds"), "git": git_head(),
           "config": str(CONFIG.relative_to(REPO_ROOT)), "config_sha256": sha256(CONFIG),
           "inputs": {str(Path(p).relative_to(REPO_ROOT)) if Path(p).is_relative_to(REPO_ROOT) else str(p):
                      sha256(p) for p in inputs},
           "python": sys.version.split()[0], "platform": platform.platform(),
           "pandas": pd.__version__}
    (Path(run_dir) / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
