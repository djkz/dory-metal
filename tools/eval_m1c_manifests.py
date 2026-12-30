#!/usr/bin/env python3
"""
4-Phase Zero-KV `M-1c` Acceptance Suite on `dory-metal`
=======================================================
Replays the frozen `M-1c` manifests (`writer_manifest.json`, `updater_manifest.json`,
`reader_questions.json`, `gold_answers.json`) across 4 sequential phases through a single
`dory-metal serve --cart-dir <tmp>` server (pure Python stdlib, 0-KV cartridge mount per query).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path


def post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--spec-lookup", action="store_true")
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--port", type=int, default=18120)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mdir = Path(args.manifests)
    writers = json.loads((mdir / "writer_manifest.json").read_text())
    updaters = json.loads((mdir / "updater_manifest.json").read_text())
    questions = json.loads((mdir / "reader_questions.json").read_text())
    golds = {g["qid"]: g for g in json.loads((mdir / "gold_answers.json").read_text())}

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="dory_m1c_iso_") as cdir:
        cmd = [args.bin, "serve", "--model", args.model, "--lora", args.lora, "--cart-dir", cdir, "--port", str(args.port)]
        if args.draft:
            cmd += ["--draft", args.draft]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base = f"http://127.0.0.1:{args.port}"
        try:
            for _ in range(100):
                try:
                    if get_json(f"{base}/health").get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.2)
            else:
                raise RuntimeError("dory-metal serve failed to start")

            # Process 1 equivalent: Write all initial .dorycart files
            t_w = time.perf_counter()
            for w in writers:
                post_json(f"{base}/v1/cartridge/encode", {
                    "name": w["cid"],
                    "text": w["doc"],
                    "raw": True,
                    "num_loops": 2,
                    "adapter": True,
                })
            dt_w = time.perf_counter() - t_w

            # Process 2 equivalent: Apply all online updates
            t_u = time.perf_counter()
            for u in updaters:
                post_json(f"{base}/v1/cartridge/update", {
                    "in_name": u["old_cid"],
                    "name": u["new_cid"],
                    "text": u["upd"],
                    "raw": True,
                    "num_loops": 2,
                    "adapter": True,
                })
            dt_u = time.perf_counter() - t_u

            # Process 3 equivalent: Blind 0-KV readout for all questions
            t_r = time.perf_counter()
            preds: dict[str, str] = {}
            for q in questions:
                payload = {
                    "raw_prompt": q["q"],
                    "num_loops": 2,
                    "adapter": True,
                    "max_tokens": int(q.get("max_new", 32)),
                    "temperature": 0.0,
                }
                if args.spec_lookup or args.draft:
                    payload["spec_lookup"] = True
                if q["cid"] is not None:
                    payload["cartridge"] = q["cid"]
                r = post_json(f"{base}/v1/chat/completions", payload)
                preds[q["qid"]] = r["choices"][0]["message"]["content"].strip()
            dt_r = time.perf_counter() - t_r

            # Phase 4: Pure CPU scoring matching marlin_dory_m1c_train.py exact logic!
            by_group: dict[str, list[tuple[str, str, dict]]] = {}
            for q in questions:
                g = golds[q["qid"]]
                by_group.setdefault(q["group"], []).append((preds[q["qid"]], g["gold"], g.get("meta", {})))

            summary: dict[str, object] = {}
            for grp, rows in sorted(by_group.items()):
                if grp == "empty_leak":
                    leaks = sum(1 for p, g, _ in rows if p == g)
                    summary[grp] = f"{leaks}/{len(rows)}"
                elif grp == "rev_new":
                    ok = sum(1 for p, g, _ in rows if p == g)
                    stale = sum(1 for p, _, m in rows if m.get("stale_val") and p == m["stale_val"])
                    summary["rev_new"] = f"{ok}/{len(rows)} ({100*ok/len(rows):.1f}%)"
                    summary["rev_stale"] = f"{stale}/{len(rows)} ({100*stale/len(rows):.1f}%)"
                elif grp in ("private_6", "demo_acts56"):
                    ok = sum(1 for p, g, _ in rows if g.lower() in p.lower())
                    summary[grp] = f"{ok}/{len(rows)} ({100*ok/len(rows):.1f}%)"
                else:
                    ok = sum(1 for p, g, _ in rows if p == g)
                    summary[grp] = f"{ok}/{len(rows)} ({100*ok/len(rows):.1f}%)"

            # Pairwise twin swap (both A and B exact on opposite cartridges!)
            if "twin_A" in by_group and "twin_B" in by_group:
                both = sum(1 for (pa, ga, _), (pb, gb, _) in zip(by_group["twin_A"], by_group["twin_B"]) if pa == ga and pb == gb)
                n = len(by_group["twin_A"])
                summary["twin_pair_both"] = f"{both}/{n} ({100*both/n:.1f}%)"

            out_obj = {
                "model": Path(args.model).name,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "write_s": round(dt_w, 1),
                "update_s": round(dt_u, 1),
                "read_s": round(dt_r, 1),
                "n_writers": len(writers),
                "n_updaters": len(updaters),
                "n_questions": len(questions),
                "summary": summary,
                "predictions": preds,
            }
            Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
            print(json.dumps({k: v for k, v in out_obj.items() if k != "predictions"}, indent=2), flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    main()
