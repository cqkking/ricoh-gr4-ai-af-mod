#!/usr/bin/env python3
"""
Colab T4 GPU Dual-Teacher Distillation v6.2 INT16 QAT trainer
for Ricoh GR IV CEVA-XM4 (K-3 III 56x38 / 38x56 U-Net).

Key v6.2 upgrades over v6.1:
  1. Warm-start from k3_v5_x3_fallback.npz (preserves 17/17 Front + 24/27 Side/Back!)
     with gentle Cosine fine-tuning (lr=3.5e-4 -> 2e-5, 18 epochs).
  2. Massive Hard-Negative Expansion: pull 3,500 non-person/non-animal indoor/clutter
     images from COCO train2017 to crush COCO_Neg FP from 22% down to <10%
     (strictly disjoint from the 300 COCO val2017 + 300 Flowers102 in hard_neg_600).
  3. Balanced Cluttered Pets (2,800 Oxford-IIIT + 1,400 COCO train2017 pets) so pets
     stay >=28/35 without crowding out human front faces.
  4. Stronger background suppression: cls_weights=[1.0, 2.8, 1.6], OHEM 2.0x (top 12%),
     stock_teacher background distillation 0.60, and strong FP weight in early stopping.
"""
import json
import os
import random
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/content")
from k3_qat_scaffold import BLOB1_LAYER_SPECS, build_pytorch_model, make_disk_psf_kernel, quantize_int16

LB_ROW_MIN = 9
LB_ACTIVE_H = 38
GRID_W = 56
GRID_H = 56
EXP_LUT = np.array([255, 199, 155, 121, 94, 73, 57, 44, 35, 27, 21, 16, 13, 10, 8, 6], dtype=np.int32)
ANIMAL_AND_PERSON_CATS = {1, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25}


def apply_disk_psf(img_hwc: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return img_hwc
    k = make_disk_psf_kernel(radius)
    kh, kw = k.shape
    py, px = kh // 2, kw // 2
    padded = np.pad(img_hwc, ((py, py), (px, px), (0, 0)), mode="reflect")
    out = np.zeros_like(img_hwc, dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            w = k[dy, dx]
            if w > 0:
                out += w * padded[dy:dy + img_hwc.shape[0], dx:dx + img_hwc.shape[1], :]
    return np.clip(out, 0.0, 255.0)


def load_wider_split(gt_path: Path, img_root: Path, max_samples: int, seed: int):
    samples = []
    if not gt_path.exists():
        return samples
    lines = gt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    i = 0
    while i < len(lines):
        rel = lines[i].strip()
        i += 1
        if not rel.endswith(".jpg"):
            continue
        if i >= len(lines):
            break
        try:
            n = int(lines[i].strip())
        except ValueError:
            continue
        i += 1
        boxes = []
        for _ in range(max(n, 1)):
            if i >= len(lines):
                break
            parts = lines[i].strip().split()
            i += 1
            if n == 0 or len(parts) < 4:
                continue
            x, y, w, h = map(float, parts[:4])
            invalid = int(parts[7]) if len(parts) > 7 else 0
            if invalid == 0 and w >= 12 and h >= 12:
                boxes.append((x, y, x + w, y + h))
        if not boxes:
            continue
        p = img_root / rel
        if p.exists():
            samples.append({
                "path": str(p), "source": "wider",
                "heads": boxes, "bodies": [],
                "has_head_gt": True, "has_body_gt": False, "is_neg": False,
            })
    rng = random.Random(seed)
    rng.shuffle(samples)
    return samples[:max_samples]


def load_oxford_pets(pet_root: Path, max_samples: int = 3686, seed: int = 42):
    xml_dir = pet_root / "annotations" / "xmls"
    img_dir = pet_root / "images"
    samples = []
    if not xml_dir.exists():
        return samples
    for xp in sorted(xml_dir.glob("*.xml")):
        try:
            tree = ET.parse(xp)
            root = tree.getroot()
            fname = root.findtext("filename")
            if not fname:
                continue
            ip = img_dir / fname
            if not ip.exists():
                ip = img_dir / (xp.stem + ".jpg")
            if not ip.exists():
                continue
            heads, bodies = [], []
            for obj in root.findall("object"):
                bb = obj.find("bndbox")
                if bb is None:
                    continue
                x1, y1 = float(bb.findtext("xmin", "0")), float(bb.findtext("ymin", "0"))
                x2, y2 = float(bb.findtext("xmax", "0")), float(bb.findtext("ymax", "0"))
                if x2 <= x1 + 4 or y2 <= y1 + 4:
                    continue
                h = y2 - y1
                heads.append((x1, y1 + 0.14 * h, x2, y2))
                bw, bh = (x2 - x1) * 1.4, h * 1.8
                cx = 0.5 * (x1 + x2)
                bodies.append((max(0.0, cx - 0.5 * bw), y1, cx + 0.5 * bw, y1 + bh))
            if heads:
                samples.append({
                    "path": str(ip), "source": "pet",
                    "heads": heads, "bodies": bodies,
                    "has_head_gt": True, "has_body_gt": False, "is_neg": False,
                })
        except Exception:
            continue
    rng = random.Random(seed)
    rng.shuffle(samples)
    return samples[:max_samples]


def fetch_coco_train_pets_and_negs(coco_root: Path, max_pets: int = 1600, max_negs: int = 3500):
    """Fetch balanced COCO train2017 cluttered cats/dogs AND non-subject indoor clutter negatives."""
    ann_path = coco_root / "annotations" / "instances_train2017.json"
    pet_dir = coco_root / "train2017_pets"
    neg_dir = coco_root / "train2017_negs"
    pet_dir.mkdir(parents=True, exist_ok=True)
    neg_dir.mkdir(parents=True, exist_ok=True)
    if not ann_path.exists():
        return [], []

    print("Parsing instances_train2017.json for pets + hard-negatives...", flush=True)
    ann = json.loads(ann_path.read_text())
    img_map = {im["id"]: im for im in ann["images"]}
    pet_boxes = {}
    has_bad = set()
    for a in ann["annotations"]:
        cid = a["category_id"]
        if cid in ANIMAL_AND_PERSON_CATS:
            has_bad.add(a["image_id"])
        if cid in (17, 18) and not a.get("iscrowd", 0):
            x, y, w, h = a["bbox"]
            if w >= 24 and h >= 24:
                pet_boxes.setdefault(a["image_id"], []).append((x, y, x + w, y + h))

    pet_ids = list(pet_boxes.keys())
    neg_ids = [im["id"] for im in ann["images"] if im["id"] not in has_bad]
    rng = random.Random(2027)
    rng.shuffle(pet_ids)
    rng.shuffle(neg_ids)
    pet_ids = pet_ids[:max_pets]
    neg_ids = neg_ids[:max_negs]

    def _dl_pet(img_id):
        info = img_map[img_id]
        fname = info["file_name"]
        dst = pet_dir / fname
        if not dst.exists() or dst.stat().st_size < 1000:
            try:
                urllib.request.urlretrieve(f"http://images.cocodataset.org/train2017/{fname}", dst)
            except Exception:
                return None
        heads, bodies = [], []
        for x1, y1, x2, y2 in pet_boxes[img_id]:
            bw, bh = x2 - x1, y2 - y1
            bodies.append((x1, y1, x2, y2))
            if bh > 1.15 * bw:
                heads.append((x1 + 0.08 * bw, y1 + 0.08 * bh, x2 - 0.08 * bw, y1 + 0.62 * bh))
            else:
                heads.append((x1 + 0.06 * bw, y1 + 0.08 * bh, x2 - 0.06 * bw, y2 - 0.12 * bh))
        return {
            "path": str(dst), "source": "coco_pet",
            "heads": heads, "bodies": bodies,
            "has_head_gt": True, "has_body_gt": True, "is_neg": False,
        }

    def _dl_neg(img_id):
        info = img_map[img_id]
        fname = info["file_name"]
        dst = neg_dir / fname
        if not dst.exists() or dst.stat().st_size < 1000:
            try:
                urllib.request.urlretrieve(f"http://images.cocodataset.org/train2017/{fname}", dst)
            except Exception:
                return None
        return {
            "path": str(dst), "source": "coco_neg",
            "heads": [], "bodies": [],
            "has_head_gt": True, "has_body_gt": True, "is_neg": True,
        }

    t0 = time.time()
    pet_samples, neg_samples = [], []
    with ThreadPoolExecutor(max_workers=32) as ex:
        for r in ex.map(_dl_pet, pet_ids):
            if r is not None:
                pet_samples.append(r)
        for r in ex.map(_dl_neg, neg_ids):
            if r is not None:
                neg_samples.append(r)
    print(f"Fetched {len(pet_samples)}/{len(pet_ids)} train2017 pets & {len(neg_samples)}/{len(neg_ids)} train2017 hard-negs in {time.time()-t0:.1f}s", flush=True)
    return pet_samples, neg_samples


def build_coco_teacher_labels(coco_root: Path, cache_path: Path):
    if cache_path.exists():
        print(f"Loading cached SOTA Teacher labels from {cache_path}", flush=True)
        return json.loads(cache_path.read_text())

    from ultralytics import YOLO

    img_dir = coco_root / "val2017"
    all_imgs = sorted(img_dir.glob("*.jpg"))
    print(f"Running SOTA Teachers (YOLO11x-pose + YOLO11x) on {len(all_imgs)} COCO val2017 images...", flush=True)
    t0 = time.time()

    pose_model = YOLO("yolo11x-pose.pt")
    det_model = YOLO("yolo11x.pt")

    records = {}
    batch_size = 32
    for i in range(0, len(all_imgs), batch_size):
        batch_paths = [str(p) for p in all_imgs[i:i + batch_size]]
        pose_res = pose_model.predict(batch_paths, imgsz=512, conf=0.35, verbose=False, half=True)
        det_res = det_model.predict(batch_paths, imgsz=512, conf=0.40, classes=[15, 16], verbose=False, half=True)

        for p_str, pr, dr in zip(batch_paths, pose_res, det_res):
            h_img, w_img = pr.orig_shape
            heads, bodies = [], []
            has_person, has_pet = False, False

            if pr.boxes is not None and len(pr.boxes) > 0 and pr.keypoints is not None:
                xyxy = pr.boxes.xyxy.cpu().numpy()
                kpts_xy = pr.keypoints.xy.cpu().numpy()
                kpts_cf = pr.keypoints.conf.cpu().numpy()
                for b_box, kxy, kcf in zip(xyxy, kpts_xy, kpts_cf):
                    bx1, by1, bx2, by2 = map(float, b_box)
                    bw, bh = bx2 - bx1, by2 - by1
                    if bw < 16 or bh < 24:
                        continue
                    has_person = True
                    bodies.append((bx1, by1, bx2, by2))

                    head_vis = [j for j in range(5) if kcf[j] > 0.30]
                    sho_vis = [j for j in (5, 6) if kcf[j] > 0.30]
                    if len(sho_vis) == 2:
                        sho_w = float(np.hypot(kxy[5][0] - kxy[6][0], kxy[5][1] - kxy[6][1]))
                        head_r = max(0.32 * sho_w, 0.08 * bh, 8.0)
                    else:
                        head_r = max(0.11 * bh, 0.22 * bw, 8.0)
                    head_r = min(head_r, 0.32 * bh, 0.45 * bw)

                    if len(head_vis) >= 2:
                        pts = kxy[head_vis]
                        hx, hy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
                        span = max(float(pts[:, 0].max() - pts[:, 0].min()),
                                   float(pts[:, 1].max() - pts[:, 1].min()))
                        r = max(head_r, 0.75 * span)
                        hx1, hy1 = max(0.0, hx - r), max(0.0, hy - 1.15 * r)
                        hx2, hy2 = min(float(w_img), hx + r), min(float(h_img), hy + 0.95 * r)
                        if hx2 - hx1 >= 8 and hy2 - hy1 >= 8:
                            heads.append((hx1, hy1, hx2, hy2))
                    elif len(head_vis) == 1:
                        hx, hy = float(kxy[head_vis[0]][0]), float(kxy[head_vis[0]][1])
                        r = head_r
                        heads.append((max(0.0, hx - r), max(0.0, hy - r),
                                      min(float(w_img), hx + r), min(float(h_img), hy + r)))
                    elif len(sho_vis) == 2:
                        sx = 0.5 * float(kxy[5][0] + kxy[6][0])
                        sy = 0.5 * float(kxy[5][1] + kxy[6][1])
                        hy = max(by1 + 0.5 * head_r, sy - 0.85 * head_r)
                        r = head_r
                        heads.append((max(0.0, sx - r), max(0.0, hy - r),
                                      min(float(w_img), sx + r), min(float(h_img), hy + r)))

            if dr.boxes is not None and len(dr.boxes) > 0:
                for b_box in dr.boxes.xyxy.cpu().numpy():
                    bx1, by1, bx2, by2 = map(float, b_box)
                    bw, bh = bx2 - bx1, by2 - by1
                    if bw < 20 or bh < 20:
                        continue
                    has_pet = True
                    bodies.append((bx1, by1, bx2, by2))
                    if bh > 1.15 * bw:
                        heads.append((bx1 + 0.08 * bw, by1 + 0.08 * bh, bx2 - 0.08 * bw, by1 + 0.62 * bh))
                    else:
                        heads.append((bx1 + 0.06 * bw, by1 + 0.08 * bh, bx2 - 0.06 * bw, by2 - 0.12 * bh))

            records[p_str] = {
                "w": w_img, "h": h_img, "heads": heads, "bodies": bodies,
                "has_person": has_person, "has_pet": has_pet,
            }
        if (i // batch_size) % 30 == 0:
            print(f"  distill progress: {min(i + batch_size, len(all_imgs))}/{len(all_imgs)} ({time.time()-t0:.1f}s)", flush=True)

    cache_path.write_text(json.dumps(records))
    print(f"SOTA Teacher labeling complete in {time.time()-t0:.1f}s", flush=True)
    return records


def preload_images_to_ram(samples, target_w=56, target_h=38):
    unique_paths = list({s["path"] for s in samples})
    t0 = time.time()
    cache = {}
    def _load(p):
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                w0, h0 = im.size
                im_s = im.resize((target_w, target_h), Image.BILINEAR)
                return p, (np.asarray(im_s, dtype=np.uint8), w0, h0)
        except Exception:
            return p, None
    with ThreadPoolExecutor(max_workers=4) as ex:
        for p, val in ex.map(_load, unique_paths):
            if val is not None:
                cache[p] = val
    print(f"Preloaded {len(cache)} images ({target_w}x{target_h}) to RAM in {time.time()-t0:.1f}s", flush=True)
    return cache


class GR4V62Dataset(Dataset):
    def __init__(self, samples, img_cache, augment: bool = True):
        self.samples = [s for s in samples if s["path"] in img_cache]
        self.img_cache = img_cache
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _rasterize(boxes, w0, h0, out_w, out_h, sx, sy, ox, oy):
        m = np.zeros((out_h, out_w), dtype=np.float32)
        for x1, y1, x2, y2 in boxes:
            gx1 = max(0, min(out_w - 1, int(np.floor(x1 * sx + ox))))
            gy1 = max(0, min(out_h - 1, int(np.floor(y1 * sy + oy))))
            gx2 = max(gx1 + 1, min(out_w, int(np.ceil(x2 * sx + ox))))
            gy2 = max(gy1 + 1, min(out_h, int(np.ceil(y2 * sy + oy))))
            if gx2 - gx1 < 2 and gx2 < out_w: gx2 += 1
            if gy2 - gy1 < 2 and gy2 < out_h: gy2 += 1
            m[gy1:gy2, gx1:gx2] = 1.0
        return m

    @staticmethod
    def _rot_boxes(boxes, w0, h0, k90):
        out = []
        for x1, y1, x2, y2 in boxes:
            if k90 == 1:   out.append((y1, w0 - x2, y2, w0 - x1))
            elif k90 == 2: out.append((w0 - x2, h0 - y2, w0 - x1, h0 - y1))
            elif k90 == 3: out.append((h0 - y2, x1, h0 - y1, x2))
        return out

    def __getitem__(self, idx):
        s = self.samples[idx]
        arr_cached, w0, h0 = self.img_cache[s["path"]]
        arr = arr_cached.copy()
        heads = list(s["heads"])
        bodies = list(s["bodies"])
        is_pet = s["source"] in ("pet", "coco_pet")

        if self.augment and random.random() < 0.5:
            arr = arr[:, ::-1, :].copy()
            heads = [(w0 - x2, y1, w0 - x1, y2) for x1, y1, x2, y2 in heads]
            bodies = [(w0 - x2, y1, w0 - x1, y2) for x1, y1, x2, y2 in bodies]

        if self.augment and is_pet:
            r_rot = random.random()
            if r_rot < 0.12:
                arr = np.rot90(arr, 2).copy()
                heads = self._rot_boxes(heads, w0, h0, 2)
                bodies = self._rot_boxes(bodies, w0, h0, 2)
            elif r_rot < 0.27:
                k90 = random.choice([1, 3])
                arr = np.rot90(arr, k90).copy()
                heads = self._rot_boxes(heads, w0, h0, k90)
                bodies = self._rot_boxes(bodies, w0, h0, k90)
                w0, h0 = h0, w0

        im = Image.fromarray(arr, "RGB")

        if self.augment:
            if random.random() < (0.25 if is_pet else 0.12):
                gamma = random.uniform(0.40, 0.70)
                a_f = (np.asarray(im, dtype=np.float32) / 255.0) ** (1.0 / gamma) * 255.0
                im = Image.fromarray(np.clip(a_f, 0, 255).astype(np.uint8), "RGB")
                im = ImageEnhance.Contrast(im).enhance(random.uniform(0.55, 0.90))
            else:
                im = ImageEnhance.Brightness(im).enhance(random.uniform(0.78, 1.22))
                im = ImageEnhance.Contrast(im).enhance(random.uniform(0.78, 1.22))
                im = ImageEnhance.Color(im).enhance(random.uniform(0.70, 1.30))

            if random.random() < 0.12:
                im = im.convert("L").convert("RGB")

            if is_pet and random.random() < 0.20:
                arr_tmp = np.asarray(im, dtype=np.float32)
                bw_pad = max(2, int(arr_tmp.shape[1] * random.uniform(0.10, 0.22)))
                red_tint = np.array([random.uniform(165, 225), random.uniform(25, 65), random.uniform(20, 55)], dtype=np.float32)
                alpha = random.uniform(0.45, 0.75)
                side = random.choice(["left", "right", "both"])
                if side in ("left", "both"):
                    arr_tmp[:, :bw_pad, :] = arr_tmp[:, :bw_pad, :] * (1 - alpha) + red_tint * alpha
                if side in ("right", "both"):
                    arr_tmp[:, -bw_pad:, :] = arr_tmp[:, -bw_pad:, :] * (1 - alpha) + red_tint * alpha
                im = Image.fromarray(np.clip(arr_tmp, 0, 255).astype(np.uint8), "RGB")

        portrait_mode = self.augment and (random.random() < 0.20)
        canvas = np.zeros((GRID_H, GRID_W, 3), dtype=np.float32)
        target = np.zeros((GRID_H, GRID_W), dtype=np.int64)
        valid = np.zeros((GRID_H, GRID_W), dtype=np.float32)

        if not portrait_mode:
            out_w, out_h = GRID_W, LB_ACTIVE_H
            if self.augment and random.random() < 0.40:
                scale = random.uniform(0.58, 0.92)
                nw, nh = max(20, int(round(out_w * scale))), max(14, int(round(out_h * scale)))
                ox, oy = random.randint(0, out_w - nw), random.randint(0, out_h - nh)
                active = np.zeros((out_h, out_w, 3), dtype=np.float32)
                active[oy:oy + nh, ox:ox + nw, :] = np.asarray(im.resize((nw, nh), Image.BILINEAR), dtype=np.float32)
                sx, sy = nw / float(w0), nh / float(h0)
            else:
                active = np.asarray(im.resize((out_w, out_h), Image.BILINEAR), dtype=np.float32)
                sx, sy, ox, oy = out_w / float(w0), out_h / float(h0), 0.0, 0.0

            if self.augment and random.random() < 0.20:
                active = apply_disk_psf(active, random.choice([1, 2]))

            col_shift = 4 if (not self.augment or random.random() < 0.55) else 0
            w_copy = GRID_W - col_shift
            canvas[LB_ROW_MIN:LB_ROW_MIN + LB_ACTIVE_H, :w_copy, :] = active[:, col_shift:, :]

            hm = self._rasterize(heads, w0, h0, out_w, out_h, sx, sy, ox, oy)[:, col_shift:]
            bm = self._rasterize(bodies, w0, h0, out_w, out_h, sx, sy, ox, oy)[:, col_shift:]
            t_act = np.zeros((LB_ACTIVE_H, w_copy), dtype=np.int64)
            if s["has_body_gt"]: t_act[bm > 0.5] = 2
            if s["has_head_gt"]: t_act[hm > 0.5] = 1
            target[LB_ROW_MIN:LB_ROW_MIN + LB_ACTIVE_H, :w_copy] = t_act
            valid[LB_ROW_MIN:LB_ROW_MIN + LB_ACTIVE_H, :w_copy] = 1.0
        else:
            out_w, out_h = LB_ACTIVE_H, GRID_H
            active = np.asarray(im.resize((out_w, out_h), Image.BILINEAR), dtype=np.float32)
            sx, sy, ox, oy = out_w / float(w0), out_h / float(h0), 0.0, 0.0
            if self.augment and random.random() < 0.18:
                active = apply_disk_psf(active, 1)
            c0 = 5
            canvas[:, c0:c0 + out_w, :] = active
            hm = self._rasterize(heads, w0, h0, out_w, out_h, sx, sy, ox, oy)
            bm = self._rasterize(bodies, w0, h0, out_w, out_h, sx, sy, ox, oy)
            t_act = np.zeros((out_h, out_w), dtype=np.int64)
            if s["has_body_gt"]: t_act[bm > 0.5] = 2
            if s["has_head_gt"]: t_act[hm > 0.5] = 1
            target[:, c0:c0 + out_w] = t_act
            valid[:, c0:c0 + out_w] = 1.0

        return (
            torch.from_numpy(canvas.transpose(2, 0, 1)),
            torch.from_numpy(target),
            torch.from_numpy(valid),
            s["source"],
        )


def save_npz(model, out_npz: Path, init_npz: Path):
    init_data = np.load(init_npz)
    mm = np.clip(np.round(model.mean_map.detach().cpu().numpy().reshape(-1)), 0, 255).astype(np.uint8)
    tensors = {
        "mean_map": mm,
        "std_map": np.asarray(init_data["std_map"], dtype=np.uint8).reshape(-1),
    }
    for attr, wname, bname, _shape, b_len, q_sh in BLOB1_LAYER_SPECS:
        layer = getattr(model, attr)
        w = layer.weight.detach().cpu().numpy().reshape(-1)
        tensors[wname] = quantize_int16(w, q_shift=q_sh)
        b_out = np.zeros(b_len, dtype=np.int16)
        if layer.bias is not None:
            b_q = quantize_int16(layer.bias.detach().cpu().numpy().reshape(-1), q_shift=0)
            b_out[: min(len(b_q), b_len)] = b_q[: min(len(b_q), b_len)]
        tensors[bname] = b_out
    for k in init_data.files:
        if k not in tensors:
            tensors[k] = init_data[k]
    np.savez_compressed(out_npz, **tensors)


def hw_p3_hit_batch(logits_np, valid_np):
    N = logits_np.shape[0]
    hm0 = np.round(logits_np[:, 0]).astype(np.int32)
    hm1 = np.round(logits_np[:, 1]).astype(np.int32)
    hm2 = np.round(logits_np[:, 2]).astype(np.int32)
    da, db = hm1 - hm0, hm1 - hm2
    ok = (da >= 0) & (db >= 0) & (valid_np > 0.5)
    o1 = np.full(hm0.shape, 512, dtype=np.int32)
    ea = np.where(da >= 16, 0, EXP_LUT[np.clip(da, 0, 15)])
    eb = np.where(db >= 16, 0, EXP_LUT[np.clip(db, 0, 15)])
    o1[ok] = (ea + eb)[ok]
    hits = np.zeros(N, dtype=bool)
    for i in range(N):
        m = o1[i]
        b1 = int(m.min())
        if b1 <= 85:
            pr, pc = np.unravel_index(np.argmin(m), m.shape)
            r0, r1 = max(0, pr - 5), min(56, pr + 6)
            c0, c1 = max(0, pc - 5), min(56, pc + 6)
            if int((m[r0:r1, c0:c1] <= 130).sum()) >= 3:
                hits[i] = True
    return hits


def main():
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GR IV v6.2 Warm-Start (from v5_x3) + 3.5k Hard-Neg QAT on {device} ===", flush=True)

    data_root = Path("/content/data")
    wider_train = load_wider_split(
        data_root / "wider/wider_face_split/wider_face_train_bbx_gt.txt",
        data_root / "wider/WIDER_train/images", max_samples=5500, seed=42,
    )
    wider_val = load_wider_split(
        data_root / "wider/wider_face_split/wider_face_val_bbx_gt.txt",
        data_root / "wider/WIDER_val/images", max_samples=500, seed=43,
    )
    pets_all = load_oxford_pets(data_root / "pets", max_samples=3686, seed=42)
    pet_train, pet_val = pets_all[:2800], pets_all[3200:]

    # Strictly exclude the 300 Flowers102 held out in hard_neg_600 (seed=2026)
    flw_all = sorted((data_root / "flowers/jpg").glob("*.jpg"))
    rng_f = random.Random(2026)
    rng_f.shuffle(flw_all)
    flw_train_pool = flw_all[300:]
    flw_samples = [{
        "path": str(p), "source": "flower", "heads": [], "bodies": [],
        "has_head_gt": True, "has_body_gt": True, "is_neg": True,
    } for p in flw_train_pool[:1400]]
    flw_train, flw_val = flw_samples[:1200], flw_samples[1200:]

    # Strictly identify the 300 COCO val2017 negatives held out in hard_neg_600 (seed=2026)
    val_ann = json.loads((data_root / "coco/annotations/instances_val2017.json").read_text())
    val_bad = {a["image_id"] for a in val_ann["annotations"] if a["category_id"] in ANIMAL_AND_PERSON_CATS}
    val_negs_all = [str(data_root / "coco/val2017" / im["file_name"]) for im in val_ann["images"]
                    if im["id"] not in val_bad and (data_root / "coco/val2017" / im["file_name"]).exists()]
    rng_c = random.Random(2026)
    rng_c.shuffle(val_negs_all)
    heldout_coco_negs = set(val_negs_all[:300])

    coco_rec = build_coco_teacher_labels(data_root / "coco", Path("/content/coco_v62_teacher.json"))
    coco_pose, coco_val_pet, coco_val_neg = [], [], []
    for p_str, rec in coco_rec.items():
        if rec["has_person"] and rec["heads"]:
            coco_pose.append({
                "path": p_str, "source": "coco_pose",
                "heads": rec["heads"], "bodies": rec["bodies"],
                "has_head_gt": True, "has_body_gt": True, "is_neg": False,
            })
        elif rec["has_pet"] and rec["heads"]:
            coco_val_pet.append({
                "path": p_str, "source": "coco_pet",
                "heads": rec["heads"], "bodies": rec["bodies"],
                "has_head_gt": True, "has_body_gt": True, "is_neg": False,
            })
        elif not rec["has_person"] and not rec["has_pet"] and p_str not in heldout_coco_negs:
            coco_val_neg.append({
                "path": p_str, "source": "coco_neg",
                "heads": [], "bodies": [],
                "has_head_gt": True, "has_body_gt": True, "is_neg": True,
            })

    coco_tr_pets, coco_tr_negs = fetch_coco_train_pets_and_negs(data_root / "coco", max_pets=1600, max_negs=3500)

    rng = random.Random(42)
    rng.shuffle(coco_pose); rng.shuffle(coco_val_neg); rng.shuffle(coco_tr_pets); rng.shuffle(coco_tr_negs)
    cp_tr, cp_va = coco_pose[:2100], coco_pose[2100:2350]
    cpet_tr, cpet_va = coco_tr_pets[:1350] + coco_val_pet[:100], coco_tr_pets[1350:1600] + coco_val_pet[100:]
    cn_tr = coco_tr_negs[:3200] + coco_val_neg[:1600]
    cn_va = coco_tr_negs[3200:3500] + coco_val_neg[1600:1800]

    print(f"Datasets: wider={len(wider_train)}/{len(wider_val)}, ox_pet={len(pet_train)}/{len(pet_val)}, "
          f"coco_pose={len(cp_tr)}/{len(cp_va)}, coco_pet={len(cpet_tr)}/{len(cpet_va)}, "
          f"coco_neg={len(cn_tr)}/{len(cn_va)}, flw={len(flw_train)}/{len(flw_val)}", flush=True)

    # Human=9,700 | Pet=4,250 | Hard-Neg=6,000 (3.5x more indoor clutter negatives!)
    train_samples = wider_train + cp_tr * 2 + pet_train + cpet_tr + cn_tr + flw_train
    val_samples = wider_val + pet_val + cp_va + cpet_va + cn_va + flw_val

    img_cache = preload_images_to_ram(train_samples + val_samples, target_w=56, target_h=38)
    train_loader = DataLoader(GR4V62Dataset(train_samples, img_cache, augment=True), batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(GR4V62Dataset(val_samples, img_cache, augment=False), batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    # Warm-start from v5_x3_fallback (keeps 17/17 Front + 24/27 Side/Back!)
    model, _ = build_pytorch_model()
    model.load_from_npz(Path("/content/k3_v5_x3_fallback.npz"))
    model = model.to(device)

    stock_teacher, _ = build_pytorch_model()
    stock_teacher.load_from_npz(Path("/content/k3_stock.npz"))
    stock_teacher = stock_teacher.to(device).eval()
    for p in stock_teacher.parameters():
        p.requires_grad_(False)

    epochs = 18
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
    cls_weights = torch.tensor([1.0, 2.8, 1.6], device=device)

    best_score = -1e9
    best_state = None

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, n_tr = 0.0, 0
        for x, tgt, valid, _ in train_loader:
            x = x.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)

            logits_q2 = model(x, quantize=True)
            logits_q0 = logits_q2 * 0.25
            ce = F.cross_entropy(logits_q0, tgt, weight=cls_weights, reduction="none") * valid

            bg_mask = (tgt == 0) & (valid > 0.5)
            with torch.no_grad():
                ohem_w = torch.ones_like(ce)
                bg_ce = ce.masked_fill(~bg_mask, -1.0).view(ce.size(0), -1)
                k_top = max(1, int(bg_ce.size(1) * 0.12))
                thr = torch.topk(bg_ce, k_top, dim=1).values[:, -1].view(-1, 1, 1)
                hard_bg = bg_mask & (ce >= thr) & (thr > 0.0)
                ohem_w[hard_bg] = 2.0
            loss_ce = (ce * ohem_w).sum() / (valid.sum() + 1e-6)

            with torch.no_grad():
                st_q0 = stock_teacher(x, quantize=True) * 0.25
                st_probs = F.softmax(st_q0, dim=1)
                distill_mask = bg_mask & (st_probs[:, 0] >= 0.85)
            stu_probs = F.softmax(logits_q0, dim=1)
            if distill_mask.any():
                loss_stock = F.mse_loss(stu_probs[:, 0][distill_mask], st_probs[:, 0][distill_mask])
            else:
                loss_stock = torch.tensor(0.0, device=device)

            head_gt = (tgt == 1).float() * valid
            head_p = stu_probs[:, 1] * valid
            inter = (head_p * head_gt).sum()
            dice_loss = 1.0 - (2.0 * inter + 1.0) / (head_p.sum() + head_gt.sum() + 1.0)

            loss = loss_ce + 0.30 * dice_loss + 0.60 * loss_stock
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tr_loss += loss.item() * x.size(0)
            n_tr += x.size(0)
        scheduler.step()

        model.eval()
        by_src = {}
        ch1_inter, ch1_union = 0.0, 0.0
        with torch.no_grad():
            for x, tgt, valid, srcs in val_loader:
                x = x.to(device, non_blocking=True)
                logits_q2 = model(x, quantize=True).cpu().numpy()
                tgt_np = tgt.numpy()
                val_np = valid.numpy()
                hits = hw_p3_hit_batch(logits_q2, val_np)

                pred1 = (np.argmax(logits_q2, axis=1) == 1) & (val_np > 0.5)
                gt1 = (tgt_np == 1) & (val_np > 0.5)
                ch1_inter += float((pred1 & gt1).sum())
                ch1_union += float((pred1 | gt1).sum())

                for i, src in enumerate(srcs):
                    d = by_src.setdefault(src, [0, 0])
                    d[0] += int(hits[i])
                    d[1] += 1

        iou1 = ch1_inter / max(1.0, ch1_union)
        wf_r = by_src.get("wider", [0, 1])[0] / max(1, by_src.get("wider", [0, 1])[1])
        cp_r = by_src.get("coco_pose", [0, 1])[0] / max(1, by_src.get("coco_pose", [0, 1])[1])
        pet_r = by_src.get("pet", [0, 1])[0] / max(1, by_src.get("pet", [0, 1])[1])
        cpet_r = by_src.get("coco_pet", [0, 1])[0] / max(1, by_src.get("coco_pet", [0, 1])[1])
        neg_fp = by_src.get("coco_neg", [0, 1])[0] / max(1, by_src.get("coco_neg", [0, 1])[1])
        flw_fp = by_src.get("flower", [0, 1])[0] / max(1, by_src.get("flower", [0, 1])[1])

        score = 0.25 * iou1 + 0.25 * wf_r + 0.25 * cp_r + 0.15 * pet_r + 0.20 * cpet_r - 0.75 * neg_fp - 0.55 * flw_fp
        star = ""
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_npz(model, Path("/content/k3_v62_qat.npz"), Path("/content/k3_stock.npz"))
            star = " *"
        print(
            f"Ep {ep:02d}/{epochs} ({time.time()-t0:4.1f}s) loss={tr_loss/n_tr:.3f} | "
            f"IoU1={iou1*100:4.1f}% WF={wf_r*100:4.1f}% Pose={cp_r*100:4.1f}% "
            f"OxPet={pet_r*100:4.1f}% CocoPet={cpet_r*100:4.1f}% | "
            f"negFP={neg_fp*100:4.1f}% flwFP={flw_fp*100:4.1f}% | score={score:.4f}{star}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        save_npz(model, Path("/content/k3_v62_qat.npz"), Path("/content/k3_stock.npz"))
    print(f"TRAINING_COMPLETE best_score={best_score:.4f} -> /content/k3_v62_qat.npz", flush=True)


if __name__ == "__main__":
    main()
