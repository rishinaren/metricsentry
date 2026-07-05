#!/usr/bin/env python
"""DAG step 6: deploy the promoted model into the scoring stage.

If step 5 promoted the challenger, copy its artifacts to the serving directory
that the Spark scorer loads. Otherwise leave the incumbent champion in place.
This is the hand-off from the training loop back into the streaming pipeline.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--decision", required=True)
    ap.add_argument("--serving-dir", required=True)
    args = ap.parse_args()

    decision = json.loads(open(args.decision).read())
    serving = Path(args.serving_dir)

    if decision.get("promoted"):
        serving.mkdir(parents=True, exist_ok=True)
        for f in Path(args.model_dir).iterdir():
            shutil.copy2(f, serving / f.name)
        (serving / "DEPLOYED.json").write_text(json.dumps({
            "challenger_version": decision["challenger_version"],
            "champion_f1": decision["challenger_f1"],
            "run_id": decision.get("run_id"),
        }, indent=2))
        print(f"[deploy] promoted challenger deployed to {serving} "
              f"(champion version={decision['champion_version_after']})")
    else:
        print(f"[deploy] no promotion; champion version "
              f"{decision['champion_version_after']} stays live at {serving}")


if __name__ == "__main__":
    main()
