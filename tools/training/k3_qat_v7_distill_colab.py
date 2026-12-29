#!/usr/bin/env python3
"""
Colab L4 GPU Dual-Teacher Distillation v7 INT16 QAT trainer (v5 T=4 soft-temp base + 1200 COCO pets + 1500 COCO hard-negs, NO OHEM)
for Ricoh GR IV CEVA-XM4 (K-3 III 56x38 U-Net).

Dual-Teacher Architecture:
  1. Foreground SOTA Teacher (YOLO11x-Pose + YOLO11x on COCO val2017):
     - Generates accurate human head boxes for FRONT, 90-deg SIDE-PROFILE, HEAD-DOWN,
       and FULL BACK-OF-HEAD using 17-keypoint head + shoulder extrapolation, plus body boxes.
     - Generates cluttered-scene cat/dog labels in COCO val2017.
  2. Background Frozen Ricoh Stock Teacher (k3_stock.npz):
     - Distills Ricoh stock's strong background suppression on Flowers102 / COCO clutter /
       non-subject pixels where stock predicts p_bg >= 0.85, preventing red-flower / wall-sticker
       false positives WITHOUT needing harsh OHEM 3x that suppressed low-contrast cats & small side heads.
  3. Balanced Augmentations:
     - Moderate HSV/color jitter + 15% grayscale + warm/red tint edge augmentation on pets (fixes R0000260)
     - Multi-scale zoom-out (0.55x-0.92x) + mild rotation (+/-15 deg) + Disk-PSF optical defocus
     - Gentle OHEM 1.5x (top 10% hardest bg pixels)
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
                "path": str(p),
                "source": "wider",
                "heads": boxes,
                "bodies": [],
                "has_head_gt": True,
                "has_body_gt": False,
                "is_neg": False,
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
                x1 = float(bb.findtext("xmin", "0"))
                y1 = float(bb.findtext("ymin", "0"))
                x2 = float(bb.findtext("xmax", "0"))
                y2 = float(bb.findtext("ymax", "0"))
                if x2 <= x1 + 4 or y2 <= y1 + 4:
                    continue
                # Trim top 14% so Ch1 centers on eyes/face instead of ear tips
                h = y2 - y1
                y1_trim = y1 + 0.14 * h
                heads.append((x1, y1_trim, x2, y2))
                # Approximate body box below/around head
                bw = (x2 - x1) * 1.4
                bh = h * 1.8
                cx = 0.5 * (x1 + x2)
                bodies.append((max(0.0, cx - 0.5 * bw), y1, cx + 0.5 * bw, y1 + bh))
            if heads:
                samples.append({
                    "path": str(ip),
                    "source": "pet",
                    "heads": heads,
                    "bodies": bodies,
                    "has_head_gt": True,
                    "has_body_gt": False,
                    "is_neg": False,
                })
        except Exception:
            continue
    rng = random.Random(seed)
    rng.shuffle(samples)
    return samples[:max_samples]



def fetch_coco_train_pets_and_negs(coco_root: Path, max_pets: int = 1200, max_negs: int = 1500):
    """Fetch balanced COCO train2017 cluttered cats/dogs AND non-subject indoor clutter negatives."""
    ann_path = coco_root / "annotations" / "instances_train2017.json"
    pet_dir = coco_root / "train2017_pets"
    neg_dir = coco_root / "train2017_negs"
    pet_dir.mkdir(parents=True, exist_ok=True)
    neg_dir.mkdir(parents=True, exist_ok=True)
    if not ann_path.exists():
        print("Warning: instances_train2017.json missing, skipping train2017 fetch.", flush=True)
        return [], []

    print("Parsing instances_train2017.json for 1200 pets + 1500 hard-negatives...", flush=True)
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
    """Run YOLO11x-Pose + YOLO11x on COCO val2017 to get SOTA head (incl. side/back/head-down) + body + pet labels."""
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

    # Map filename -> {heads, bodies, is_pet, is_person}
    records = {}
    batch_size = 32
    for i in range(0, len(all_imgs), batch_size):
        batch_paths = [str(p) for p in all_imgs[i:i + batch_size]]
        pose_res = pose_model.predict(batch_paths, imgsz=512, conf=0.35, verbose=False, half=True)
        det_res = det_model.predict(batch_paths, imgsz=512, conf=0.40, classes=[15, 16], verbose=False, half=True)

        for p_str, pr, dr in zip(batch_paths, pose_res, det_res):
            h_img, w_img = pr.orig_shape
            heads, bodies = [], []
            has_person = False
            has_pet = False

            # 1. Human heads (front, side-profile, head-down, back-of-head!) + bodies from YOLO11x-pose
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

                    # Head keypoints: 0=nose, 1=leye, 2=reye, 3=lear, 4=rear; shoulders: 5=lsho, 6=rsho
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
                        hx = float(pts[:, 0].mean())
                        hy = float(pts[:, 1].mean())
                        span = max(float(pts[:, 0].max() - pts[:, 0].min()),
                                   float(pts[:, 1].max() - pts[:, 1].min()))
                        r = max(head_r, 0.75 * span)
                        hx1 = max(0.0, hx - r)
                        hy1 = max(0.0, hy - 1.15 * r)
                        hx2 = min(float(w_img), hx + r)
                        hy2 = min(float(h_img), hy + 0.95 * r)
                        if hx2 - hx1 >= 8 and hy2 - hy1 >= 8:
                            heads.append((hx1, hy1, hx2, hy2))
                    elif len(head_vis) == 1:
                        hx, hy = float(kxy[head_vis[0]][0]), float(kxy[head_vis[0]][1])
                        r = head_r
                        heads.append((max(0.0, hx - r), max(0.0, hy - r),
                                      min(float(w_img), hx + r), min(float(h_img), hy + r)))
                    elif len(sho_vis) == 2:
                        # Full back-of-head / head-down: extrapolate above shoulder midpoint!
                        sx = 0.5 * float(kxy[5][0] + kxy[6][0])
                        sy = 0.5 * float(kxy[5][1] + kxy[6][1])
                        hy = max(by1 + 0.5 * head_r, sy - 0.85 * head_r)
                        r = head_r
                        heads.append((max(0.0, sx - r), max(0.0, hy - r),
                                      min(float(w_img), sx + r), min(float(h_img), hy + r)))

            # 2. Cluttered-scene cats/dogs from YOLO11x
            if dr.boxes is not None and len(dr.boxes) > 0:
                for b_box in dr.boxes.xyxy.cpu().numpy():
                    bx1, by1, bx2, by2 = map(float, b_box)
                    bw, bh = bx2 - bx1, by2 - by1
                    if bw < 20 or bh < 20:
                        continue
                    has_pet = True
                    bodies.append((bx1, by1, bx2, by2))
                    # Upper-central head prior only when no human head overlaps
                    if not has_person:
                        # Don't guess exact head pixel for curled pets; supervise body + soft upper region
                        pass

            records[p_str] = {
                "path": p_str,
                "heads": heads,
                "bodies": bodies,
                "has_person": has_person,
                "has_pet": has_pet,
            }
        if (i // batch_size) % 25 == 0:
            print(f"  Teacher labeled {min(i + batch_size, len(all_imgs))}/{len(all_imgs)} ({time.time()-t0:.1f}s)", flush=True)

    # Split into positive teacher-labeled persons/pets vs clean hard negatives
    pos_person, pos_pet, negs = [], [], []
    for rec in records.values():
        if rec["has_person"] and rec["heads"]:
            pos_person.append({
                "path": rec["path"],
                "source": "coco_pose",
                "heads": rec["heads"],
                "bodies": rec["bodies"],
                "has_head_gt": True,
                "has_body_gt": True,
                "is_neg": False,
            })
        elif rec["has_pet"] and not rec["has_person"]:
            pos_pet.append({
                "path": rec["path"],
                "source": "coco_pet",
                "heads": [],
                "bodies": rec["bodies"],
                "has_head_gt": False,
                "has_body_gt": True,
                "is_neg": False,
            })
        elif not rec["has_person"] and not rec["has_pet"]:
            negs.append({
                "path": rec["path"],
                "source": "coco_neg",
                "heads": [],
                "bodies": [],
                "has_head_gt": True,
                "has_body_gt": True,
                "is_neg": True,
            })

    del pose_model, det_model
    torch.cuda.empty_cache()
    out = {"pos_person": pos_person, "pos_pet": pos_pet, "negs": negs}
    cache_path.write_text(json.dumps(out))
    print(f"Teacher done in {time.time()-t0:.1f}s: coco_pose={len(pos_person)}, coco_pet={len(pos_pet)}, coco_neg={len(negs)}", flush=True)
    return out


def load_flowers_neg(flowers_root: Path, max_samples: int = 1200, seed: int = 42):
    jpg_dir = flowers_root / "jpg"
    if not jpg_dir.exists():
        return []
    imgs = sorted(jpg_dir.glob("*.jpg"))
    rng = random.Random(seed)
    rng.shuffle(imgs)
    return [{
        "path": str(p),
        "source": "flower_neg",
        "heads": [],
        "bodies": [],
        "has_head_gt": True,
        "has_body_gt": True,
        "is_neg": True,
    } for p in imgs[:max_samples]]


def preload_images_to_ram(samples, target_w=112, target_h=76):
    from concurrent.futures import ThreadPoolExecutor
    unique_paths = list({s["path"] for s in samples})
    t0 = time.time()
    cache = {}
    def _load(path):
        im = Image.open(path).convert("RGB")
        w0, h0 = im.size
        im_s = im.resize((target_w, target_h), Image.BILINEAR)
        return path, (np.asarray(im_s, dtype=np.uint8), w0, h0)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for path, val in ex.map(_load, unique_paths):
            cache[path] = val
    print(f"Preloaded {len(cache)} images ({target_w}x{target_h}) to RAM in {time.time()-t0:.1f}s", flush=True)
    return cache


class GR4V5Dataset(Dataset):
    def __init__(self, samples, img_cache, augment: bool = True):
        self.samples = samples
        self.img_cache = img_cache
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def _rasterize_boxes(self, boxes, w_orig, h_orig, sx, sy, ox, oy):
        mask = np.zeros((LB_ACTIVE_H, GRID_W), dtype=np.float32)
        for (x1, y1, x2, y2) in boxes:
            gx1 = max(0, int(np.floor(x1 * sx + ox)))
            gy1 = max(0, int(np.floor(y1 * sy + oy)))
            gx2 = min(GRID_W, int(np.ceil(x2 * sx + ox)))
            gy2 = min(LB_ACTIVE_H, int(np.ceil(y2 * sy + oy)))
            if gx2 > gx1 and gy2 > gy1:
                mask[gy1:gy2, gx1:gx2] = 1.0
        return mask

    def __getitem__(self, idx):
        s = self.samples[idx]
        arr_cached, w0, h0 = self.img_cache[s["path"]]
        im = Image.fromarray(arr_cached, "RGB")
        ch, cw = arr_cached.shape[:2]
        rsx, rsy = cw / float(w0), ch / float(h0)
        heads = [(x1 * rsx, y1 * rsy, x2 * rsx, y2 * rsy) for (x1, y1, x2, y2) in s["heads"]]
        bodies = [(x1 * rsx, y1 * rsy, x2 * rsx, y2 * rsy) for (x1, y1, x2, y2) in s["bodies"]]
        w0, h0 = cw, ch

        if self.augment:
            # 1. Horizontal flip (50%)
            if random.random() < 0.5:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
                heads = [(w0 - x2, y1, w0 - x1, y2) for (x1, y1, x2, y2) in heads]
                bodies = [(w0 - x2, y1, w0 - x1, y2) for (x1, y1, x2, y2) in bodies]

            # 2. Color / brightness / contrast / saturation jitter (moderate, avoids crushing cats)
            if random.random() < 0.65:
                im = ImageEnhance.Brightness(im).enhance(random.uniform(0.65, 1.35))
                im = ImageEnhance.Contrast(im).enhance(random.uniform(0.75, 1.30))
                im = ImageEnhance.Color(im).enhance(random.uniform(0.55, 1.45))

            # 3. 15% Grayscale -> forces shape features over pure skin/flower color
            if random.random() < 0.15:
                im = im.convert("L").convert("RGB")

            # 4. Synthetic warm/red background border on pets (20%) -> fixes R0000260!
            if s["source"] == "pet" and random.random() < 0.22:
                arr_tmp = np.asarray(im, dtype=np.float32).copy()
                # Add a red/warm paper-like tint band on top or side edge
                band_w = int(w0 * random.uniform(0.15, 0.30))
                if random.random() < 0.5:
                    arr_tmp[:, :band_w, 0] = np.clip(arr_tmp[:, :band_w, 0] * 0.5 + 110.0, 0, 255)
                    arr_tmp[:, :band_w, 1] *= 0.45
                    arr_tmp[:, :band_w, 2] *= 0.40
                else:
                    arr_tmp[:, -band_w:, 0] = np.clip(arr_tmp[:, -band_w:, 0] * 0.5 + 110.0, 0, 255)
                    arr_tmp[:, -band_w:, 1] *= 0.45
                    arr_tmp[:, -band_w:, 2] *= 0.40
                im = Image.fromarray(arr_tmp.astype(np.uint8), "RGB")

        # 5. Multi-scale zoom-out (0.55x-0.92x, p=0.35) -> boosts small side-profile recall
        if self.augment and not s["is_neg"] and random.random() < 0.35:
            scale = random.uniform(0.55, 0.92)
            nw = max(16, int(round(GRID_W * scale)))
            nh = max(12, int(round(LB_ACTIVE_H * scale)))
            im_s = im.resize((nw, nh), Image.BILINEAR)
            ox = random.randint(0, GRID_W - nw)
            oy = random.randint(0, LB_ACTIVE_H - nh)
            # Random muted background canvas
            bg_col = np.array([random.randint(25, 180), random.randint(25, 180), random.randint(25, 180)], dtype=np.float32)
            active = np.broadcast_to(bg_col, (LB_ACTIVE_H, GRID_W, 3)).copy()
            active[oy:oy + nh, ox:ox + nw, :] = np.asarray(im_s, dtype=np.float32)
            sx, sy = nw / float(w0), nh / float(h0)
        else:
            im_s = im.resize((GRID_W, LB_ACTIVE_H), Image.BILINEAR)
            active = np.asarray(im_s, dtype=np.float32)
            sx, sy = GRID_W / float(w0), LB_ACTIVE_H / float(h0)
            ox, oy = 0.0, 0.0

        # 6. Mild Disk-PSF defocus (p=0.25)
        if self.augment and random.random() < 0.25:
            active = apply_disk_psf(active, random.choice([1, 2]))

        # Letterbox into 56x56 (rows 9..47)
        canvas = np.zeros((GRID_H, GRID_W, 3), dtype=np.float32)
        canvas[LB_ROW_MIN:LB_ROW_MIN + LB_ACTIVE_H, :, :] = active

        head_m = self._rasterize_boxes(heads, w0, h0, sx, sy, ox, oy)
        body_m = self._rasterize_boxes(bodies, w0, h0, sx, sy, ox, oy)

        # Target class map (0=bg, 1=head, 2=body) and UniDet supervision mask
        target = np.zeros((LB_ACTIVE_H, GRID_W), dtype=np.int64)
        valid = np.ones((LB_ACTIVE_H, GRID_W), dtype=np.float32)

        if s["has_body_gt"]:
            target[body_m > 0.5] = 2
        if s["has_head_gt"]:
            target[head_m > 0.5] = 1

        # Partial annotation masking:
        # - On wider / pet (no full body GT): mask out non-head pixels? No, bg is known outside head; only mask body if body_m unmarked
        # - On coco_pet (body GT, no exact head GT): mask out inside body so Ch1 isn't penalized for firing on cat head!
        if not s["has_head_gt"] and s["has_body_gt"]:
            valid[body_m > 0.5] = 0.25  # soft weight on body, don't kill Ch1 inside cat

        x_chw = torch.from_numpy(canvas.transpose(2, 0, 1))
        return (
            x_chw,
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
            tensors[k] = np.asarray(init_data[k])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **tensors)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GR4 v7 (v5 T=4 base + 1200 pets + 1500 negs, NO OHEM) on {device} ===", flush=True)

    data_root = Path("/content/data")
    wider_train = load_wider_split(
        data_root / "wider" / "wider_face_split" / "wider_face_train_bbx_gt.txt",
        data_root / "wider" / "WIDER_train" / "images",
        max_samples=5500, seed=42,
    )
    wider_val = load_wider_split(
        data_root / "wider" / "wider_face_split" / "wider_face_val_bbx_gt.txt",
        data_root / "wider" / "WIDER_val" / "images",
        max_samples=500, seed=42,
    )
    pets = load_oxford_pets(data_root / "pets", max_samples=3686, seed=42)
    coco_t = build_coco_teacher_labels(data_root / "coco", Path("/content/coco_teacher_v5.json"))
    t_pets, t_negs = fetch_coco_train_pets_and_negs(data_root / "coco", max_pets=1200, max_negs=1500)
    flowers = load_flowers_neg(data_root / "flowers", max_samples=1200, seed=42)

    # Split 90/10 for pets, coco_pose, coco_pet, coco_neg, train2017 pets/negs, flowers
    def split90(lst):
        k = int(len(lst) * 0.90)
        return lst[:k], lst[k:]

    pet_tr, pet_va = split90(pets)
    cpose_tr, cpose_va = split90(coco_t["pos_person"])
    cpet_tr, cpet_va = split90(coco_t["pos_pet"])
    cneg_tr, cneg_va = split90(coco_t["negs"])
    tpet_tr, tpet_va = split90(t_pets)
    tneg_tr, tneg_va = split90(t_negs)
    flw_tr, flw_va = split90(flowers)

    # Keep exact v5 balance + mild 1x mix of 1200 COCO cluttered pets & 1500 COCO hard-negatives
    train_samples = wider_train + pet_tr + cpose_tr * 2 + cpet_tr * 2 + tpet_tr + cneg_tr + tneg_tr + flw_tr
    val_samples = wider_val + pet_va + cpose_va + tpet_va + cneg_va + tneg_va + flw_va
    random.Random(42).shuffle(train_samples)

    print(
        f"Train={len(train_samples)} (wider={len(wider_train)}, pet={len(pet_tr)}, "
        f"coco_pose={len(cpose_tr)}x2, coco_pet={len(cpet_tr)}x2, train_pet={len(tpet_tr)}, "
        f"coco_neg={len(cneg_tr)}, train_neg={len(tneg_tr)}, flower={len(flw_tr)}) | "
        f"Val={len(val_samples)}",
        flush=True,
    )

    img_cache = preload_images_to_ram(train_samples + val_samples, target_w=56, target_h=38)
    train_loader = DataLoader(GR4V5Dataset(train_samples, img_cache, augment=True), batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(GR4V5Dataset(val_samples, img_cache, augment=False), batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    # Student model (warm-start from Ricoh stock weights)
    model, _ = build_pytorch_model()
    model.load_from_npz(Path("/content/k3_stock.npz"))
    model = model.to(device)

    # Teacher 2: Frozen Ricoh Stock model for background anti-FP distillation!
    stock_teacher, _ = build_pytorch_model()
    stock_teacher.load_from_npz(Path("/content/k3_stock.npz"))
    stock_teacher = stock_teacher.to(device).eval()
    for p in stock_teacher.parameters():
        p.requires_grad_(False)

    epochs = 24
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    cls_weights = torch.tensor([1.0, 4.5, 2.2], device=device)

    best_score = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for x, tgt, valid, _ in train_loader:
            x = x.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)

            logits = model(x, quantize=True)[:, :, LB_ROW_MIN:LB_ROW_MIN + LB_ACTIVE_H, :]
            ce = F.cross_entropy(logits, tgt, weight=cls_weights, reduction="none") * valid

            # NO OHEM in v7: rely on balanced 1500 COCO hard-negatives + stock bg distillation
            bg_mask = (tgt == 0) & (valid > 0.5)
            loss_ce = ce.sum() / (valid.sum() + 1e-6)

            # Frozen Ricoh Stock Background Distillation:
            # Where GT is background AND Ricoh stock strongly predicts background (p_bg >= 0.85),
            # anchor student p_bg -> stock p_bg so red flowers & clutter never trigger false positives!
            with torch.no_grad():
                st_logits = stock_teacher(x, quantize=True)[:, :, LB_ROW_MIN:LB_ROW_MIN + LB_ACTIVE_H, :]
                st_probs = F.softmax(st_logits, dim=1)
                distill_mask = bg_mask & (st_probs[:, 0] >= 0.85)
            stu_probs = F.softmax(logits, dim=1)
            if distill_mask.any():
                loss_stock = F.mse_loss(stu_probs[:, 0][distill_mask], st_probs[:, 0][distill_mask])
            else:
                loss_stock = torch.tensor(0.0, device=device)

            # Soft Dice on Ch1 head to sharpen small side-profile head clusters
            head_gt = (tgt == 1).float() * valid
            head_p = stu_probs[:, 1] * valid
            inter = (head_p * head_gt).sum()
            dice_loss = 1.0 - (2.0 * inter + 1.0) / (head_p.sum() + head_gt.sum() + 1.0)

            loss = loss_ce + 0.35 * dice_loss + 0.30 * loss_stock
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            tr_loss += loss.item() * x.size(0)
            n_tr += x.size(0)
        scheduler.step()

        # Validation
        model.eval()
        va_loss = 0.0
        n_va = 0
        inter_h, union_h = 0.0, 0.0
        stats = {k: [0, 0] for k in ("wider", "pet", "coco_pose", "coco_neg", "flower_neg")}
        with torch.no_grad():
            for x, tgt, valid, srcs in val_loader:
                x = x.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                valid = valid.to(device, non_blocking=True)
                logits = model(x, quantize=True)[:, :, LB_ROW_MIN:LB_ROW_MIN + LB_ACTIVE_H, :]
                ce = F.cross_entropy(logits, tgt, weight=cls_weights, reduction="none") * valid
                va_loss += (ce.sum() / (valid.sum() + 1e-6)).item() * x.size(0)
                n_va += x.size(0)

                probs = F.softmax(logits, dim=1)
                pred_h = probs[:, 1] >= 0.55
                gt_h = tgt == 1
                inter_h += (pred_h & gt_h).sum().item()
                union_h += (pred_h | gt_h).sum().item()

                o1 = torch.clamp((1.0 - probs[:, 1]) * 512.0, 0.0, 512.0)
                for b_i, src in enumerate(srcs):
                    if src not in stats:
                        continue
                    stats[src][1] += 1
                    hit = (o1[b_i].min().item() <= 85.0) and ((o1[b_i] <= 130.0).sum().item() >= 3)
                    if hit:
                        stats[src][0] += 1

        iou = inter_h / (union_h + 1e-6)
        wf_r = stats["wider"][0] / max(1, stats["wider"][1])
        pt_r = stats["pet"][0] / max(1, stats["pet"][1])
        cp_r = stats["coco_pose"][0] / max(1, stats["coco_pose"][1])
        neg_fp = stats["coco_neg"][0] / max(1, stats["coco_neg"][1])
        flw_fp = stats["flower_neg"][0] / max(1, stats["flower_neg"][1])
        score = 0.35 * iou + 0.25 * cp_r + 0.20 * wf_r + 0.20 * pt_r - 0.35 * neg_fp - 0.25 * flw_fp

        print(
            f"Ep {ep:02d}/{epochs} ({time.time()-t0:4.1f}s) | tr={tr_loss/n_tr:.4f} va={va_loss/n_va:.4f} | "
            f"IoU={iou*100:.1f}% wf={wf_r*100:.1f}% pose={cp_r*100:.1f}% pet={pt_r*100:.1f}% | "
            f"negFP={neg_fp*100:.1f}% flwFP={flw_fp*100:.1f}% | score={score:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    out_npz = Path("/content/k3_v7_qat.npz")
    save_npz(model, out_npz, Path("/content/k3_stock.npz"))
    print(f"SAVED {out_npz} ({out_npz.stat().st_size} B) best_score={best_score:.4f}", flush=True)
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
