#!/usr/bin/env python3
"""
Apples-to-apples public benchmark evaluation (WIDER FACE n=600, COCO val2017 Person/Head/Cat/Dog/Neg)
for Ricoh GR IV CEVA-XM4 DSP models (k3_stock, v5_x2.5, v5_x3.0) under exact GR IV hardware pipeline.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from k3_qat_scaffold import build_pytorch_model
from k3_dsp_align import EXP_LUT

DATA_DIR = Path("/content/bench_public")
ANIMAL_AND_PERSON = {1, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25}


def preprocess_56x56(img_path: Path):
    """Exact GR IV landscape 96x64 -> 56x38 -> 56x56 letterbox (rows 9..47)."""
    im = Image.open(img_path).convert("RGB")
    w0, h0 = im.size
    im96 = im.resize((96, 64), Image.BILINEAR)
    im56 = im96.resize((56, 38), Image.BILINEAR)
    arr = np.asarray(im56, dtype=np.float32)  # (38, 56, 3)
    canvas = np.zeros((56, 56, 3), dtype=np.float32)
    canvas[9:47, :, :] = arr
    return canvas.transpose(2, 0, 1), w0, h0


EXP_LUT_NP = np.array([255, 199, 155, 121, 94, 73, 57, 44, 35, 27, 21, 16, 13, 10, 8, 6, 0], dtype=np.int32)

def eval_o1_hw_landscape(logits_56, col_off=4):
    o1 = np.full((38, 56), 512, dtype=np.int32)
    sl = np.rint(logits_56[:, 9:47, :56 - col_off]).astype(np.int32)
    da = sl[1] - sl[0]
    db = sl[1] - sl[2]
    m = (da >= 0) & (db >= 0)
    if m.any():
        ea = EXP_LUT_NP[np.clip(da, 0, 16)]
        eb = EXP_LUT_NP[np.clip(db, 0, 16)]
        sub = np.where(m, ea + eb, 512)
        o1[:, col_off:] = sub
    return o1


def phase3_peak(o1):
    b1 = int(o1.min())
    if b1 > 85:
        return False, None, None
    br, bc = np.unravel_index(int(np.argmin(o1)), o1.shape)
    r0, r1 = max(0, br - 5), min(38, br + 6)
    c0, c1 = max(0, bc - 5), min(56, bc + 6)
    lcnt = int((o1[r0:r1, c0:c1] <= 130).sum())
    if lcnt < 3:
        return False, None, None
    return True, (bc + 0.5) / 56.0, (br + 0.5) / 38.0


def hit_any_box(px, py, boxes_norm, tol=0.08):
    for x1, y1, x2, y2 in boxes_norm:
        if (x1 - tol) <= px <= (x2 + tol) and (y1 - tol) <= py <= (y2 + tol):
            return True
    return False


def load_wider_val(n=600, seed=42):
    gt_path = DATA_DIR / "wider" / "wider_face_split" / "wider_face_val_bbx_gt.txt"
    img_root = DATA_DIR / "wider" / "WIDER_val" / "images"
    lines = gt_path.read_text().splitlines()
    items = []
    i = 0
    while i < len(lines):
        rel = lines[i].strip()
        i += 1
        if not rel or i >= len(lines):
            break
        cnt = int(lines[i].strip())
        i += 1
        boxes = []
        for _ in range(max(cnt, 1)):
            if i >= len(lines):
                break
            parts = lines[i].strip().split()
            i += 1
            if cnt == 0 or len(parts) < 4:
                continue
            x, y, w, h = map(float, parts[:4])
            if w >= 4 and h >= 4:
                boxes.append((x, y, x + w, y + h))
        if boxes:
            p = img_root / rel
            if p.exists():
                items.append((p, boxes))
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:n]


def load_coco_sets(seed=42):
    inst = json.loads((DATA_DIR / "coco" / "annotations" / "instances_val2017.json").read_text())
    kps = json.loads((DATA_DIR / "coco" / "annotations" / "person_keypoints_val2017.json").read_text())
    img_root = DATA_DIR / "coco" / "val2017"
    img_map = {im["id"]: im for im in inst["images"]}

    person_boxes, cat_boxes, dog_boxes = {}, {}, {}
    has_subject = set()
    for a in inst["annotations"]:
        cid = a["category_id"]
        if cid in ANIMAL_AND_PERSON:
            has_subject.add(a["image_id"])
        if a.get("iscrowd", 0):
            continue
        x, y, w, h = a["bbox"]
        if w < 8 or h < 8:
            continue
        if cid == 1:
            person_boxes.setdefault(a["image_id"], []).append((x, y, x + w, y + h))
        elif cid == 17:
            cat_boxes.setdefault(a["image_id"], []).append((x, y, x + w, y + h))
        elif cid == 18:
            dog_boxes.setdefault(a["image_id"], []).append((x, y, x + w, y + h))

    head_boxes = {}
    for a in kps["annotations"]:
        if a.get("iscrowd", 0):
            continue
        kp = a["keypoints"]
        # 0:nose, 1:leye, 2:reye, 3:lear, 4:rear, 5:lsh, 6:rsh
        pts = [(kp[j * 3], kp[j * 3 + 1]) for j in range(5) if kp[j * 3 + 2] > 0]
        shs = [(kp[j * 3], kp[j * 3 + 1]) for j in (5, 6) if kp[j * 3 + 2] > 0]
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
            span = max(max(xs) - min(xs), max(ys) - min(ys))
            if shs and len(shs) == 2:
                sh_w = abs(shs[0][0] - shs[1][0])
                r = max(span * 0.85, sh_w * 0.35, 10.0)
            else:
                bx, by, bw, bh = a["bbox"]
                r = max(span * 0.9, min(bw, bh) * 0.18, 10.0)
            head_boxes.setdefault(a["image_id"], []).append((cx - r, cy - r, cx + r, cy + r))

    rng = random.Random(seed)
    def build_list(bmap, limit=None):
        ids = list(bmap.keys())
        rng.shuffle(ids)
        if limit:
            ids = ids[:limit]
        out = []
        for iid in ids:
            p = img_root / img_map[iid]["file_name"]
            if p.exists():
                out.append((p, bmap[iid]))
        return out

    neg_ids = [im["id"] for im in inst["images"] if im["id"] not in has_subject]
    rng.shuffle(neg_ids)
    negs = [(img_root / img_map[iid]["file_name"], []) for iid in neg_ids[:1000] if (img_root / img_map[iid]["file_name"]).exists()]

    return {
        "coco_person": build_list(person_boxes, 1000),
        "coco_head": build_list(head_boxes, 1000),
        "coco_cat": build_list(cat_boxes, None),
        "coco_dog": build_list(dog_boxes, None),
        "coco_neg": negs,
    }


def preload_set(items):
    xs, boxes_norm, max_w_norm = [], [], []
    for p, bxs in items:
        x, w0, h0 = preprocess_56x56(p)
        xs.append(x)
        bn = [(x1 / w0, y1 / h0, x2 / w0, y2 / h0) for (x1, y1, x2, y2) in bxs]
        boxes_norm.append(bn)
        mw = max([(x2 - x1) for (x1, _, x2, _) in bn], default=0.0)
        max_w_norm.append(mw)
    return torch.from_numpy(np.stack(xs, axis=0)), boxes_norm, max_w_norm


def run_model_on_cache(model, x_tensor, boxes_norm, max_w_norm, is_neg=False, min_w=0.0):
    n_tot, n_hit, n_any = 0, 0, 0
    bs = 128
    with torch.no_grad():
        for i in range(0, len(x_tensor), bs):
            xb = x_tensor[i:i + bs]
            logits = model(xb, quantize=True).numpy()
            for j in range(len(logits)):
                idx = i + j
                if min_w > 0.0 and max_w_norm[idx] < min_w:
                    continue
                n_tot += 1
                o1 = eval_o1_hw_landscape(logits[j], col_off=4)
                trig, px, py = phase3_peak(o1)
                if trig:
                    n_any += 1
                    if not is_neg and hit_any_box(px, py, boxes_norm[idx]):
                        n_hit += 1
    return n_hit, n_any, n_tot


def main():
    t0 = time.time()
    print("Loading datasets...", flush=True)
    wider = load_wider_val(600, seed=42)
    coco = load_coco_sets(seed=42)
    sets = {"wider_600": wider, **coco}
    cache = {}
    for k, v in sets.items():
        cache[k] = preload_set(v)
        print(f"  Preloaded {k}: n={len(v)}", flush=True)
    print(f"Preload done in {time.time()-t0:.1f}s\n", flush=True)

    models_spec = [
        ("k3_stock", "/content/k3_stock.npz", 1.0),
        ("v5_x2.5", "/content/k3_v5_qat.npz", 2.5),
        ("v5_x3.0", "/content/k3_v5_x3_fallback.npz", 1.0),
    ]

    for name, path, scale in models_spec:
        model, _ = build_pytorch_model()
        model.load_from_npz(Path(path))
        if abs(scale - 1.0) > 1e-6:
            with torch.no_grad():
                model.head.weight.mul_(scale)
                if model.head.bias is not None:
                    model.head.bias.mul_(scale)
        model.eval()
        print(f"=== {name} ===", flush=True)
        for k in ("wider_600", "coco_person", "coco_head", "coco_cat", "coco_dog", "coco_neg"):
            xt, bn, mw = cache[k]
            is_neg = (k == "coco_neg")
            hit, any_h, tot = run_model_on_cache(model, xt, bn, mw, is_neg=is_neg)
            if is_neg:
                print(f"  {k:12s} (n={tot:4d}): FP = {any_h:4d}/{tot} ({100.0*any_h/max(1,tot):.1f}%)", flush=True)
            else:
                print(f"  {k:12s} (n={tot:4d}): SpatialHit = {hit:4d}/{tot} ({100.0*hit/max(1,tot):.1f}%) | AnyTrig = {any_h:4d}/{tot} ({100.0*any_h/max(1,tot):.1f}%)", flush=True)
                if k == "wider_600":
                    h_med, a_med, t_med = run_model_on_cache(model, xt, bn, mw, is_neg=False, min_w=0.08)
                    print(f"  wider_w>=8%  (n={t_med:4d}): SpatialHit = {h_med:4d}/{t_med} ({100.0*h_med/max(1,t_med):.1f}%) | AnyTrig = {a_med:4d}/{t_med} ({100.0*a_med/max(1,t_med):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
