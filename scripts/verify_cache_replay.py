"""Replay every main and ablation cell from the LLM response cache alone (no API, no GPU) into a temporary
folder and compare each task with the logged record (checker result, memories used, number of LLM calls).

  python scripts/verify_cache_replay.py

Writes results/tables/cache_replay_check.csv (one row per cell) and .md (summary). A mismatch means the logged
run received a different response than the one the cache holds for the same request: this happened when two
identical requests missed the cache at the same moment during the parallel grid run (the cache now keeps the
first response and returns it to both callers)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["REM_CACHE_ONLY"] = "1"
os.environ.setdefault("REM_VLLM_URL", "http://cache-only.invalid/v1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from run_experiments import load_frozen_scorers, scorer_for  # noqa: E402

from rem.agent.runner import run_cell  # noqa: E402
from rem.baselines.conditions import ALL  # noqa: E402
from rem.corruption.inject import make_bank  # noqa: E402
from rem.env.tasks import generate_splits  # noqa: E402
from rem.llm.client import LLMClient  # noqa: E402
from rem.memory.store import load_jsonl  # noqa: E402


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    scorers = load_frozen_scorers()
    tasks = generate_splits()["test"]
    clean = load_jsonl(ROOT / "results" / "banks" / "clean_bank.jsonl")
    banks = {}
    llm = LLMClient(cfg["backend"], max_tokens=cfg["max_tokens"], reasoning_effort=cfg["reasoning_effort"])
    tmp = Path(tempfile.mkdtemp())
    cells = sorted(p for blk in ("main", "ablation") for p in (ROOT / "results" / "raw" / blk).glob("*__*.jsonl"))

    def one(path: Path):
        cname, mode, r, s = path.stem.split("__")
        rate, seed = int(r[1:]) / 100, int(s[1:])
        if (rate, seed) not in banks:
            banks[(rate, seed)] = make_bank(clean, rate, seed)[0]
        cond = ALL[cname]
        recs = run_cell(llm, cond, mode, tasks, banks[(rate, seed)], scorer_for(cond, scorers), seed, path.stem,
                        tmp / path.parent.name / path.name, workers=8, k=cfg["retrieval_k"],
                        max_turns=cfg["max_turns"], max_attempts=cfg["max_attempts"])
        orig = {d["task_id"]: d for d in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if d}
        same_success = sum(r["success"] == orig[r["task_id"]]["success"] for r in recs)
        identical = sum(r["success"] == orig[r["task_id"]]["success"] and r["used_ids"] == orig[r["task_id"]]["used_ids"]
                        and r["llm_calls"] == orig[r["task_id"]]["llm_calls"] for r in recs)
        return {"block": path.parent.name, "cell": path.stem, "tasks": len(recs), "identical": identical,
                "same_success": same_success, "logged_success": sum(o["success"] for o in orig.values()),
                "replayed_success": sum(r["success"] for r in recs)}

    for (r, s) in {(int(p.stem.split("__")[2][1:]) / 100, int(p.stem.split("__")[3][1:])) for p in cells}:
        banks[(r, s)] = make_bank(clean, r, s)[0]
    with ThreadPoolExecutor(16) as ex:
        rows = list(ex.map(one, cells))
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "tables"
    df.to_csv(out / "cache_replay_check.csv", index=False)
    summ = df.groupby("block")[["tasks", "identical", "same_success", "logged_success", "replayed_success"]].sum().reset_index()
    summ["identical_%"] = (100 * summ.identical / summ.tasks).round(2)
    summ["same_success_%"] = (100 * summ.same_success / summ.tasks).round(2)
    (out / "cache_replay_check.md").write_text(summ.to_markdown(index=False))
    print(summ.to_string(index=False))
    print("LLM calls made:", llm.stats["calls"], "(must be 0)")


if __name__ == "__main__":
    main()
