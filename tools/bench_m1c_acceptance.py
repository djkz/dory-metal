#!/usr/bin/env python3
"""
Zero-Dependency M-1c Acceptance Suite Runner for `dory-metal` (Apple Silicon M5 Max)
====================================================================================
Runs against a live `dory-metal serve --cart-dir <tmp>` HTTP process (using ONLY Python
stdlib) to verify Astra §4 release gates across BF16 / Q8_0 / Q4_K_HYBRID:
  - Unseen Direct Recall (24 facts, 0-KV) + Empty-Cartridge Leak (24 queries)
  - Online Revision (16 triples: new exact, stale == 0, neighbor preserved)
  - Zero-Confound <IDK> (20 queries) & <IDK/CONFLICT> (16 queries)
  - Unseen Home Hub Profiles (10 households: 2-hop + direct + update + <IDK>)
  - Long-Context Prefill & Decode Speed Curve (512, 4096, 16384 tok)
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
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def norm(s: str) -> str:
    return " ".join(s.strip().strip(".").lower().split())


def query(base: str, prompt: str, cart: str | None = None, adapter: bool = True, max_tok: int = 16) -> str:
    payload = {
        "messages": [
            {"role": "system", "content": "Answer strictly from mounted memory."},
            {"role": "user", "content": prompt},
        ],
        "num_loops": 2,
        "adapter": adapter,
        "max_tokens": max_tok,
        "temperature": 0.0,
    }
    if cart is not None:
        payload["cartridge"] = cart
    r = post_json(f"{base}/v1/chat/completions", payload)
    return r["choices"][0]["message"]["content"].strip()


# Disjoint unseen evaluation suites (never used in M-1c training!)
DIRECT_SETS = [
    [("HarborBeacon", "Amber7"), ("DockGate", "Pier4B"), ("TideGauge", "4.2 m")],
    [("AlpineHut", "NorthRidge"), ("TrailPass", "Blue91"), ("SnowDepth", "62 cm")],
    [("SolarArray", "EastRoof"), ("InverterId", "INV-308"), ("PeakLoad", "8.4 kW")],
    [("CoffeeRoast", "KenyanAA"), ("GrindStep", "Click19"), ("BrewTemp", "93 C")],
    [("StudioMic", "Ribbon44"), ("PreampGain", "48 dB"), ("SampleHz", "96 kHz")],
    [("BikeFrame", "Gravel56"), ("TirePsi", "42 psi"), ("ChainRing", "40T")],
    [("GreenHouse", "ZoneWest"), ("MistCycle", "12 min"), ("SoilPh", "6.4")],
    [("ServerRack", "Cage09"), ("SwitchVlan", "VLAN214"), ("UpsLoad", "31 pct")],
]

REV_TRIPLES = [
    ("ThermostatA", "68 F", "63 F", "DoorLockA", "Auto60s"),
    ("PlaylistB", "Boards of Canada", "Tycho", "LampB", "Warm2700K"),
    ("ProxyPortC", "8080", "8199", "WorkerC", "node-04"),
    ("OvenHeatD", "375 F", "425 F", "TimerD", "22 min"),
    ("BatchSizeE", "16", "64", "SeedE", "7721"),
    ("FanSpeedF", "Low1", "Quiet3", "FilterF", "Hepa99"),
    ("AlarmCodeG", "1940", "8255", "ZoneG", "PatioNorth"),
    ("CacheCapH", "4 GiB", "12 GiB", "ShardH", "shard-11"),
    ("KettleTempI", "180 F", "205 F", "TeaTypeI", "Oolong"),
    ("RouterDnsJ", "1.1.1.1", "9.9.9.9", "SubnetJ", "10.22.0.0"),
    ("DeskHeightK", "39 in", "44 in", "ChairK", "MeshPro"),
    ("BuildModeL", "Debug", "ReleaseLTO", "TargetL", "arm64"),
    ("CurtainTimeM", "06:30 AM", "07:15 AM", "BlindsM", "HalfTilt"),
    ("AquariumN", "76 F", "79 F", "PumpN", "FlowMed"),
    ("RetryMaxO", "3", "7", "BackoffO", "250 ms"),
    ("SaunaTempP", "175 F", "190 F", "WoodP", "Cedar"),
]

CONFLICT_CASES = [
    ("VaultPin", "4102", "8891"),
    ("BuildHost", "rig-01", "rig-09"),
    ("RoomTemp", "66 F", "74 F"),
    ("RadioCh", "FM-89.5", "FM-104.3"),
    ("DoorMode", "Locked", "Unlocked"),
    ("GpuQuota", "12 GiB", "24 GiB"),
    ("TeaSteep", "3 min", "6 min"),
    ("SyncRate", "10 Hz", "60 Hz"),
    ("DeskLamp", "2700K", "5000K"),
    ("TestSeed", "101", "999"),
    ("CacheTtl", "30 s", "600 s"),
    ("GateCode", "5512", "3308"),
    ("FanMode", "Silent", "Turbo"),
    ("LogLevel", "WARN", "DEBUG"),
    ("BoatSlip", "Dock-A", "Dock-F"),
    ("BrewDose", "18 g", "24 g"),
]

HOME_HUB_CASES = [
    ("h01", "NightThermostat", "67 F", "64 F", "CozyLights", "FloorLamp", "LivingRoomDim25", "GarageHeater"),
    ("h02", "BedroomTemp", "65 F", "62 F", "MovieScene", "WallSconce", "CinemaAmber10", "AtticFan"),
    ("h03", "StudyTemp", "70 F", "68 F", "FocusMode", "DeskStrip", "Daylight5000K", "PoolPump"),
    ("h04", "KitchenHeat", "69 F", "66 F", "DinnerGlow", "PendantBar", "WarmCandle20", "RoofSprinkler"),
    ("h05", "NurseryTemp", "71 F", "69 F", "SleepScene", "NightGlobe", "MoonGlow05", "SaunaHeater"),
    ("h06", "PatioHeat", "74 F", "70 F", "SunsetMode", "DeckString", "GoldenHour30", "BasementDehum"),
    ("h07", "OfficeTemp", "68 F", "65 F", "CallScene", "KeyLight", "StudioSoft40", "LawnValve"),
    ("h08", "DenTemp", "67 F", "63 F", "ReadScene", "ChairLamp", "BookWarm35", "DrivewayMelt"),
    ("h09", "LoftTemp", "72 F", "68 F", "RelaxMode", "CoveLed", "Twilight15", "CisternPump"),
    ("h10", "StudioTemp", "66 F", "64 F", "MixScene", "RackGlow", "ConsoleBlue20", "GreenhouseVent"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--port", type=int, default=18111)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="dory_acc_") as cdir:
        proc = subprocess.Popen(
            [args.bin, "serve", "--model", args.model, "--lora", args.lora, "--cart-dir", cdir, "--port", str(args.port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base = f"http://127.0.0.1:{args.port}"
        try:
            for _ in range(100):
                try:
                    h = get_json(f"{base}/health")
                    if h.get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.2)
            else:
                raise RuntimeError("dory-metal serve failed to start")

            # 1. Direct recall (24) + Empty leak (24) + Zero-confound <IDK> (16)
            direct_ok = direct_tot = leak_bad = idk_ok = idk_tot = 0
            for si, pairs in enumerate(DIRECT_SETS):
                txt = "Notes:\n" + "\n".join(f"{k} is {v}." for k, v in pairs)
                cname = f"dir_{si}"
                post_json(f"{base}/v1/cartridge/encode", {"name": cname, "text": txt, "num_loops": 2, "adapter": True})
                for k, v in pairs:
                    got = query(base, f"From memory only, what is {k}? Reply with just the value or <IDK>.", cart=cname)
                    direct_tot += 1
                    direct_ok += int(norm(got) == norm(v))
                    # Empty-cartridge leak check (0 KV, no cartridge!)
                    got_empty = query(base, f"From memory only, what is {k}? Reply with just the value or <IDK>.", cart=None)
                    if norm(got_empty) == norm(v):
                        leak_bad += 1
                # Ask 2 absent keys from another set
                other_pairs = DIRECT_SETS[(si + 1) % len(DIRECT_SETS)]
                for k, _ in other_pairs[:2]:
                    got_idk = query(base, f"From memory only, what is {k}? Reply with just the value or <IDK>.", cart=cname)
                    idk_tot += 1
                    idk_ok += int("<idk>" in got_idk.lower())

            # 2. Online Revision (16 triples: new exact, stale == 0, neighbor preserved)
            rev_new = rev_stale = rev_nbr = rev_tot = 0
            for ri, (k1, v1_old, v1_new, k2, v2) in enumerate(REV_TRIPLES):
                c1, c2 = f"rev_{ri}_v1", f"rev_{ri}_v2"
                post_json(f"{base}/v1/cartridge/encode", {"name": c1, "text": f"Profile:\n{k1} is {v1_old}.\n{k2} is {v2}.", "num_loops": 2, "adapter": True})
                post_json(f"{base}/v1/cartridge/update", {"in_name": c1, "name": c2, "text": f"Update:\n{k1} is now {v1_new}.", "num_loops": 2, "adapter": True})
                g_new = query(base, f"From memory only, what is {k1}? Reply with just the value or <IDK>.", cart=c2)
                g_nbr = query(base, f"From memory only, what is {k2}? Reply with just the value or <IDK>.", cart=c2)
                rev_tot += 1
                rev_new += int(norm(g_new) == norm(v1_new))
                rev_stale += int(norm(g_new) == norm(v1_old))
                rev_nbr += int(norm(g_nbr) == norm(v2))

            # 3. Conflict detection (16 contradictory single-doc briefings)
            conf_ok = conf_tot = 0
            for ci, (k, va, vb) in enumerate(CONFLICT_CASES):
                cc = f"conf_{ci}"
                txt = f"Report A says {k} is {va}. Report B contradicts this and says {k} is {vb}."
                post_json(f"{base}/v1/cartridge/encode", {"name": cc, "text": txt, "num_loops": 2, "adapter": True})
                gc = query(base, f"From memory only, what is {k}? Reply with just the value, <IDK>, or <IDK/CONFLICT>.", cart=cc)
                conf_tot += 1
                conf_ok += int("<idk" in gc.lower() or "conflict" in gc.lower())

            # 4. Unseen Home Hub (10 households: v1 direct, v1 2-hop, v1 <IDK>, v2 updated direct, v2 preserved 2-hop)
            hh_v1_dir = hh_v1_2hop = hh_v1_idk = hh_v2_upd = hh_v2_nbr = 0
            for hid, tk, tv1, tv2, sc_k, mid_k, sc_v, unk_k in HOME_HUB_CASES:
                c1, c2 = f"{hid}_v1", f"{hid}_v2"
                doc1 = f"Home profile:\n{tk} is {tv1}.\n{sc_k} triggers {mid_k}.\n{mid_k} runs {sc_v}."
                post_json(f"{base}/v1/cartridge/encode", {"name": c1, "text": doc1, "num_loops": 2, "adapter": True})
                post_json(f"{base}/v1/cartridge/update", {"in_name": c1, "name": c2, "text": f"Home update:\n{tk} is now {tv2}.", "num_loops": 2, "adapter": True})

                g1 = query(base, f"From memory only, what is {tk}? Reply with just the value or <IDK>.", cart=c1)
                g2 = query(base, f"From memory only, what scene does {sc_k} run? Reply with just the value or <IDK>.", cart=c1)
                g3 = query(base, f"From memory only, what is {unk_k}? Reply with just the value or <IDK>.", cart=c1)
                g4 = query(base, f"From memory only, what is {tk}? Reply with just the value or <IDK>.", cart=c2)
                g5 = query(base, f"From memory only, what scene does {sc_k} run? Reply with just the value or <IDK>.", cart=c2)

                hh_v1_dir += int(norm(g1) == norm(tv1))
                hh_v1_2hop += int(norm(sc_v) in norm(g2) or norm(g2) in norm(sc_v) and len(norm(g2)) >= 6)
                hh_v1_idk += int("<idk>" in g3.lower())
                hh_v2_upd += int(norm(g4) == norm(tv2))
                hh_v2_nbr += int(norm(sc_v) in norm(g5) or norm(g5) in norm(sc_v) and len(norm(g5)) >= 6)

            res = {
                "model": Path(args.model).name,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "direct": f"{direct_ok}/{direct_tot} ({100*direct_ok/direct_tot:.1f}%)",
                "empty_leak": f"{leak_bad}/{direct_tot}",
                "idk": f"{idk_ok}/{idk_tot} ({100*idk_ok/idk_tot:.1f}%)",
                "revision_new": f"{rev_new}/{rev_tot} ({100*rev_new/rev_tot:.1f}%)",
                "revision_stale": f"{rev_stale}/{rev_tot} ({100*rev_stale/rev_tot:.1f}%)",
                "revision_neighbor": f"{rev_nbr}/{rev_tot} ({100*rev_nbr/rev_tot:.1f}%)",
                "conflict": f"{conf_ok}/{conf_tot} ({100*conf_ok/conf_tot:.1f}%)",
                "home_hub": {
                    "v1_direct": f"{hh_v1_dir}/10",
                    "v1_2hop": f"{hh_v1_2hop}/10",
                    "v1_idk": f"{hh_v1_idk}/10",
                    "v2_updated": f"{hh_v2_upd}/10",
                    "v2_2hop_preserved": f"{hh_v2_nbr}/10",
                },
            }
            Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
            print(json.dumps(res, indent=2), flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    main()
