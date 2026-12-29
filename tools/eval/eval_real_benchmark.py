#!/usr/bin/env python3
"""
Pre-condition hardware-exact offline benchmark gate for Ricoh GR IV CEVA-XM4 DSP AF models.
Curated from real GR IV camera shots R0000154.JPG .. R0000260.JPG (85 raw -> 79 deduplicated).
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from k3_qat_scaffold import build_pytorch_model
from k3_dsp_align import EXP_LUT

BENCH_DIR = Path("/home/syz/dev/gr4-workspace/out/benchmark_154_260")

def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

def sensor_to_upright(ar, sc, hw_ori):
    if hw_ori == 0:   return (sc + 0.5) / 56.0, (ar + 0.5) / 38.0
    elif hw_ori == 1: return (ar + 0.5) / 38.0, (55.5 - sc) / 56.0
    elif hw_ori == 2: return (55.5 - sc) / 56.0, (37.5 - ar) / 38.0
    else:             return (37.5 - ar) / 38.0, (sc + 0.5) / 56.0

def eval_o1_hw(logits_56, orient=0, col_off=4):
    o1 = np.full((38, 56), 512, dtype=np.int32)
    for ar in range(38):
        sr = 9 + ar
        for sc in range(56):
            if orient == 0:   tr, tc = sr, sc
            elif orient == 1: tr, tc = 55 - sc, sr
            elif orient == 2: tr, tc = 55 - sr, 55 - sc
            else:             tr, tc = sc, 55 - sr
            tc_adj = tc - col_off
            if 0 <= tc_adj < 56:
                v0 = int(round(logits_56[0, tr, tc_adj]))
                v1 = int(round(logits_56[1, tr, tc_adj]))
                v2 = int(round(logits_56[2, tr, tc_adj]))
                da, db = v1 - v0, v1 - v2
                if da >= 0 and db >= 0:
                    ea = 0 if da >= 16 else int(EXP_LUT[da])
                    eb = 0 if db >= 16 else int(EXP_LUT[db])
                    o1[ar, sc] = ea + eb
    return o1

def build_curated_manifest():
    hw = json.load(open(BENCH_DIR / "hw_eval_summary.json"))
    gt = json.load(open(BENCH_DIR / "gt_85.json"))

    # Drop near-duplicate frames (keep newer frame from each hd<=5 pair)
    drop_dup = set(a for a, b, hd in hw["dup_pairs"])

    records = []
    for idx, it in enumerate(hw["items"]):
        fn = it["fname"]
        g = gt[fn]
        persons = [p for p in g["persons"] if p["conf"] >= 0.30]
        pets = [p for p in g["pets"] if p["conf"] >= 0.25]

        # Valid target boxes = ALL person head boxes + ALL pet boxes
        # Ignore tiny corner artifacts (area < 0.008) when classifying primary category
        main_persons = [p for p in persons if box_area(p["body_box"]) >= 0.03]
        main_pets = [p for p in pets if box_area(p["box"]) >= 0.015]

        # Primary category: if pet is present and larger/more central than corner hand/arm, it's pet_cat_dog
        p_area = max([box_area(p["body_box"]) for p in main_persons], default=0.0)
        pet_area = max([box_area(p["box"]) for p in main_pets], default=0.0)

        if main_pets and (not main_persons or pet_area >= 0.45 * p_area):
            cat = "pet_cat_dog"
        elif main_persons:
            poses = [p["pose"] for p in main_persons]
            if any(ps in ("side_profile", "back_or_occluded") for ps in poses) and not all(ps == "front" for ps in poses):
                cat = "human_side_back"
            else:
                cat = "human_front"
        elif persons:
            cat = "human_side_back" if any(p["pose"] != "front" for p in persons) else "human_front"
        elif pets:
            cat = "pet_cat_dog"
        else:
            cat = "negative_bg"

        target_boxes = [p["head_box"] for p in persons] + [p["box"] for p in pets]
        body_boxes = [p["body_box"] for p in persons] + [p["box"] for p in pets]

        records.append({
            "idx": idx, "fname": fn,
            "status": "drop_dup" if fn in drop_dup else "keep",
            "cat": cat, "hw_ori": it["hw_ori"], "exif_ori": it["exif_ori"],
            "luma_mean": it["luma_mean"], "sharp": it["sharp"],
            "target_boxes": target_boxes, "body_boxes": body_boxes,
            "n_persons": len(persons), "n_pets": len(pets),
        })

    manifest = {
        "total": len(records),
        "kept": sum(r["status"] == "keep" for r in records),
        "dropped_dups": sorted(drop_dup),
        "records": records,
    }
    with open(BENCH_DIR / "curated_manifest_79.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest

def run_o1_for_npz(npz_path, X_t, hw_oris, head_scale=1.0):
    net, _ = build_pytorch_model()
    net.load_from_npz(Path(npz_path))
    if head_scale != 1.0:
        with torch.no_grad():
            net.head.weight.mul_(head_scale)
            net.head.bias.mul_(head_scale)
    net.eval()
    with torch.no_grad():
        logits = net(X_t, quantize=True).numpy()
    arr = np.zeros((len(hw_oris), 38, 56), dtype=np.int16)
    for i in range(len(hw_oris)):
        arr[i] = eval_o1_hw(logits[i], orient=int(hw_oris[i]), col_off=4)
    return arr

def score_o1(o1_arr, records, peak_max=85, other_max=130, min_local=3, strong_peak=None, strong_min_local=None):
    cats = ["human_front", "human_side_back", "pet_cat_dog", "negative_bg"]
    st = {c: {"n": 0, "tp": 0, "body": 0, "wrong": 0, "miss": 0} for c in cats}
    misses, wrongs = [], []
    for r in records:
        if r["status"] != "keep":
            continue
        c = r["cat"]
        st[c]["n"] += 1
        m = o1_arr[r["idx"]]
        b1 = int(m.min())
        pr, pc = np.unravel_index(np.argmin(m), m.shape)
        r0, r1 = max(0, pr-5), min(38, pr+6)
        c0, c1 = max(0, pc-5), min(56, pc+6)
        lcnt = int((m[r0:r1, c0:c1] <= other_max).sum())
        if strong_peak is not None and b1 <= strong_peak:
            fired = (lcnt >= strong_min_local)
        else:
            fired = (b1 <= peak_max) and (lcnt >= min_local)
        ux, uy = sensor_to_upright(pr, pc, r["hw_ori"])
        if not fired:
            st[c]["miss"] += 1
            if c != "negative_bg":
                misses.append((r["fname"], c, b1, lcnt))
        else:
            pad = 0.08
            in_tgt = any((bx1-pad <= ux <= bx2+pad and by1-pad <= uy <= by2+pad) for bx1,by1,bx2,by2 in r["target_boxes"])
            in_body = any((bx1-pad <= ux <= bx2+pad and by1-pad <= uy <= by2+pad) for bx1,by1,bx2,by2 in r["body_boxes"])
            if in_tgt:
                st[c]["tp"] += 1
            elif in_body:
                st[c]["body"] += 1
            else:
                st[c]["wrong"] += 1
                wrongs.append((r["fname"], c, b1, lcnt, round(ux,2), round(uy,2)))
    return st, misses, wrongs


def eval_hard_neg_600(npz_path, head_scale=1.0):
    neg_path = BENCH_DIR / "hard_neg_600.npz"
    if not neg_path.exists():
        return None
    d = np.load(neg_path)
    X_neg = torch.from_numpy(d["X"].astype(np.float32))
    sources = [str(s) for s in d["sources"]]
    net, _ = build_pytorch_model()
    net.load_from_npz(Path(npz_path))
    if head_scale != 1.0:
        with torch.no_grad():
            net.head.weight.mul_(head_scale)
            net.head.bias.mul_(head_scale)
    net.eval()
    with torch.no_grad():
        logits = net(X_neg, quantize=True).numpy()
    hm0 = np.round(logits[:, 0, 9:47, :52]).astype(np.int32)
    hm1 = np.round(logits[:, 1, 9:47, :52]).astype(np.int32)
    hm2 = np.round(logits[:, 2, 9:47, :52]).astype(np.int32)
    da, db = hm1 - hm0, hm1 - hm2
    valid = (da >= 0) & (db >= 0)
    o1 = np.full(hm0.shape, 512, dtype=np.int32)
    ea = np.where(da >= 16, 0, EXP_LUT[np.clip(da, 0, 15)])
    eb = np.where(db >= 16, 0, EXP_LUT[np.clip(db, 0, 15)])
    o1[valid] = (ea + eb)[valid]
    c_fp, c_n, f_fp, f_n = 0, 0, 0, 0
    for i, s in enumerate(sources):
        m = o1[i]
        b1 = int(m.min())
        fired = False
        if b1 <= 85:
            pr, pc = np.unravel_index(np.argmin(m), m.shape)
            r0, r1 = max(0, pr - 5), min(38, pr + 6)
            c0, c1 = max(0, pc - 5), min(52, pc + 6)
            if int((m[r0:r1, c0:c1] <= 130).sum()) >= 3:
                fired = True
        if s == "coco_neg":
            c_n += 1; c_fp += int(fired)
        else:
            f_n += 1; f_fp += int(fired)
    return {"coco_fp": c_fp, "coco_n": c_n, "flower_fp": f_fp, "flower_n": f_n,
            "total_fp": c_fp + f_fp, "total_n": c_n + f_n}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, default=None, help="Evaluate a single .npz against pre-condition gate")
    ap.add_argument("--head-scale", type=float, default=1.0)
    args = ap.parse_args()

    manifest = build_curated_manifest()
    records = manifest["records"]
    x_npz = np.load(BENCH_DIR / "hw_exact_85.npz")
    X_t = torch.from_numpy(x_npz["X"].astype(np.float32))
    hw_oris = x_npz["hw_oris"]

    cats_cnt = {}
    for r in records:
        if r["status"] == "keep":
            cats_cnt[r["cat"]] = cats_cnt.get(r["cat"], 0) + 1
    print(f"Curated Benchmark: {manifest['kept']}/{manifest['total']} kept (dropped {len(manifest['dropped_dups'])} near-dups: {manifest['dropped_dups']})")
    print(f"Categories: {cats_cnt}\n")

    if args.npz:
        o1 = run_o1_for_npz(args.npz, X_t, hw_oris, args.head_scale)
        st, misses, wrongs = score_o1(o1, records)
        pos_n = sum(st[c]["n"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        pos_tp = sum(st[c]["tp"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        pos_w = sum(st[c]["wrong"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        neg = eval_hard_neg_600(args.npz, args.head_scale)
        tp_pct = 100.0 * pos_tp / pos_n
        print(f"Target {args.npz}:")
        print(f"  79-Real-Shots : Front={st['human_front']['tp']}/{st['human_front']['n']} | Side/Bk={st['human_side_back']['tp']}/{st['human_side_back']['n']} | Pet={st['pet_cat_dog']['tp']}/{st['pet_cat_dog']['n']} | TotalTP={pos_tp}/{pos_n} ({tp_pct:.1f}%) | WrongLoc={pos_w} | Miss={len(misses)}")
        if neg:
            fp_pct = 100.0 * neg['total_fp'] / neg['total_n']
            print(f"  600-Hard-Neg  : COCO_Neg={neg['coco_fp']}/{neg['coco_n']} ({100*neg['coco_fp']/neg['coco_n']:.1f}%) | Flower={neg['flower_fp']}/{neg['flower_n']} ({100*neg['flower_fp']/neg['flower_n']:.1f}%) | TotalFP={neg['total_fp']}/{neg['total_n']} ({fp_pct:.1f}%)")
            gate_ok = (tp_pct >= 84.0) and (pos_w <= 3) and (fp_pct <= 12.0)
            print(f"  PRE-COND GATE : {'PASS' if gate_ok else 'HOLD/REVIEW'} (criteria: RealTP>=84%, WrongLoc<=3, HardNegFP<=12%)")
        return

    suite = [
        ("stock",     "/home/syz/dev/gr4-workspace/out/k3_qat_v2/k3_stock.npz", 1.0),
        ("v3",        "/home/syz/dev/gr4-workspace/out/k3_qat_v3/k3_v3_qat.npz", 1.0),
        ("v4",        "/home/syz/dev/gr4-workspace/out/k3_qat_v4/k3_v4_qat.npz", 1.0),
        ("v5_raw",    "/home/syz/dev/gr4-workspace/out/k3_qat_v5/k3_v5_qat.npz", 1.0),
        ("v5_x2",     "/home/syz/dev/gr4-workspace/out/k3_qat_v5/k3_v5_qat.npz", 2.0),
        ("v5_x3",     "/home/syz/dev/gr4-workspace/out/k3_qat_v5/k3_v5_qat.npz", 3.0),
        ("v5_x4head", "/home/syz/dev/gr4-workspace/out/k3_qat_v5/k3_v5_qat.npz", 4.0),
    ]
    print(f"{'Model':10s} | {'Front':8s} | {'Side/Bk':8s} | {'Pet':8s} | {'Total TP':14s} | {'Body':4s} | {'Wrong':5s} | {'Miss':4s}")
    print("-" * 80)
    o1_cache = {}
    for name, path, sc in suite:
        o1 = run_o1_for_npz(path, X_t, hw_oris, sc)
        o1_cache[name] = o1
        st, misses, wrongs = score_o1(o1, records)
        pos_n = sum(st[c]["n"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        tp = sum(st[c]["tp"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        bd = sum(st[c]["body"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        wr = sum(st[c]["wrong"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        ms = sum(st[c]["miss"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        print(f"{name:10s} | {st['human_front']['tp']:2d}/{st['human_front']['n']:2d}    | {st['human_side_back']['tp']:2d}/{st['human_side_back']['n']:2d}    | {st['pet_cat_dog']['tp']:2d}/{st['pet_cat_dog']['n']:2d}    | {tp:2d}/{pos_n:2d} ({100*tp/pos_n:5.1f}%) | {bd:4d} | {wr:5d} | {ms:4d}")
        if name == "v5_x4head":
            print(f"  v5_x4head MISS ({len(misses)}): {misses}")
            print(f"  v5_x4head WRONG ({len(wrongs)}): {wrongs}")

    # Gate sweep on v5_x4head & v3
    print("\n--- Gate Threshold Sweep on v5_x4head ---")
    for pk, oth, ml, spk, sml, label in [
        (65, 115, 6, None, None, "Phase1 (65/115/6)"),
        (85, 130, 3, None, None, "Phase3 (85/130/3)"),
        (85, 130, 4, 40,   2,    "Dual-Tier (<=40:2, <=85:4)"),
        (75, 125, 4, 35,   2,    "Dual-Tier Strict (<=35:2, <=75:4)"),
        (95, 135, 3, None, None, "Relaxed (95/135/3)"),
    ]:
        st, _, _ = score_o1(o1_cache["v5_x4head"], records, pk, oth, ml, spk, sml)
        pos_n = sum(st[c]["n"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        tp = sum(st[c]["tp"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        wr = sum(st[c]["wrong"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        ms = sum(st[c]["miss"] for c in ["human_front", "human_side_back", "pet_cat_dog"])
        print(f"  {label:34s} -> TP={tp:2d}/{pos_n} ({100*tp/pos_n:5.1f}%) | Wrong={wr:2d} | Miss={ms:2d}")

if __name__ == "__main__":
    main()
