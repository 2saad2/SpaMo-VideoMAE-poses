# scripts/detect_bboxes.py
# -*- coding: utf-8 -*-
"""
Détecte la bbox personne sur **tout** un split Phoenix14T (train/dev/test).
▪ lit le fichier *_info.npy         (Phoenix14T/preprocess/<split>_info.npy)
▪ pour chaque entrée → dossier d'images fullFrame-256x256px/<folder>/*.jpg
▪ produit 1 fichier .npy / vidéo   (shape [n_frames, 5])
--------------------------------------------------------------

Exemple :
$ python scripts/detect_bboxes.py \
    --cfg  checkpoints/rtmdet_s_8xb32-300e_coco.py \
    --ckpt checkpoints/rtmdet_s_8xb32-300e_coco.pth \
    --anno_root preprocess/Phoenix14T \
    --vid_root  /data/Datasets/Phoenix14T \
    --out_dir   /data/bboxes/P14T \
    --mode      train
"""

from __future__ import annotations
import argparse, os, os.path as osp, json
from pathlib import Path
from typing import List, Optional, Tuple

from omegaconf import OmegaConf

import csv
import matplotlib.pyplot as plt

import cv2, numpy as np, tqdm
from spamo.detection.rtmdet_person import RTMDetPersonDetector, DetectorConfig
from utils.helpers import get_img_list   # déjà présent dans utils/helpers.py

def _merge_yaml_defaults(args, parser):
    """Charge un YAML si --config est fourni, remplit les args manquants avec
    les valeurs du YAML, mais n’écrase JAMAIS ce que tu as donné en CLI.
    Crée aussi args._modes (liste) à partir de --mode ou du YAML (modes: [...])."""

    if not args.config:
        # Pas de YAML -> on exige que tout soit fourni en CLI (ou defaults)
        if not all([args.cfg, args.ckpt, args.anno_root, args.vid_root, args.out_dir]) or (args.mode is None):
            raise ValueError("Sans --config, tu dois fournir --cfg, --ckpt, --anno_root, --vid_root, --out_dir et --mode.")
        args._modes = [args.mode]
        return args

    # 1) Charger YAML
    y = OmegaConf.load(args.config)

    # petite aide pour lire y['a']['b'] proprement
    def Y(path, default=None):
        return OmegaConf.select(y, path, default=default)

    # 2) Dataset & chemins: si non fournis en CLI, on prend YAML
    args.anno_root = args.anno_root or Y("dataset.anno_root")
    args.vid_root  = args.vid_root  or Y("dataset.vid_root")
    args.out_dir   = args.out_dir   or Y("out_dir")

    # 3) Détecteur: chemins et device
    args.cfg    = args.cfg  or Y("detector.cfg_path")
    args.ckpt   = args.ckpt or Y("detector.ckpt_path")
    args.device = args.device or Y("detector.device", args.device)

    # 4) Numériques: on n’écrase avec le YAML que si la valeur CLI est restée au *default parser*
    if parser.get_default("score_thr") == args.score_thr:
        v = Y("detector.score_thr");   args.score_thr = float(v) if v is not None else args.score_thr
    if parser.get_default("ema_alpha") == args.ema_alpha:
        v = Y("detector.ema_alpha");   args.ema_alpha = float(v) if v is not None else args.ema_alpha

    # 5) scale (alias possible: enlarge_scale)
    v_scale_yaml   = Y("detector.scale")
    v_enlarge_yaml = Y("detector.enlarge_scale")
    if parser.get_default("enlarge_scale") == args.enlarge_scale:
        if v_scale_yaml is not None:
            args.enlarge_scale = float(v_scale_yaml)
        elif v_enlarge_yaml is not None:
            args.enlarge_scale = float(v_enlarge_yaml)

    # 6) Bool: si le flag CLI n’a pas été passé (reste False), on peut prendre le YAML
    if not args.keep_last_on_miss:
        v = Y("detector.keep_last_on_miss")
        if v is not None:
            args.keep_last_on_miss = bool(v)

    # 7) Modes: si --mode absent, on prend la liste 'modes' du YAML
    if args.mode is None:
        modes = Y("modes", [])
        if modes:
            args._modes = list(modes)   # ex ['train','dev','test'] ou ['dev']
        else:
            raise ValueError("Aucun mode fourni (ni --mode, ni 'modes' dans le YAML).")
    else:
        args._modes = [args.mode]

    # 8) Expand ~
    for k in ["anno_root", "vid_root", "out_dir", "cfg", "ckpt"]:
        v = getattr(args, k, None)
        if isinstance(v, str):
            setattr(args, k, os.path.expanduser(v))

    # 9) Validations finales
    required = ["cfg", "ckpt", "anno_root", "vid_root", "out_dir"]
    missing = [k for k in required if not getattr(args, k, None)]
    if missing:
        raise ValueError(f"Paramètres manquants après merge YAML/CLI: {missing}")

    return args


# -------------------- argument parser --------------------
def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None,
                   help="Chemin vers un YAML de config. Les flags CLI priment.")
    
    p.add_argument("--cfg")
    p.add_argument("--ckpt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--anno_root")
    p.add_argument("--vid_root")
    p.add_argument("--out_dir")
    p.add_argument("--mode",  choices=["train", "dev", "test"], default=None)
    # params détection
    p.add_argument("--score_thr",   type=float, default=0.35)
    p.add_argument("--ema_alpha",   type=float, default=0.50)
    p.add_argument("--enlarge_scale",       type=float, default=1.30)
    p.add_argument("--keep_last_on_miss", action="store_true")
    p.add_argument("--overwrite", action="store_true",
                   help="Ré-extrait même si le .npy existe déjà.")
    return p

def maybe_visualize(frames: List[np.ndarray],
                    bboxes: List[Optional[np.ndarray]],
                    out_video_path: str,
                    fps: float) -> None:
    """Optionally write a side-by-side visualization video with bboxes."""
    H, W = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (W, H))
    for img, b in zip(frames, bboxes):
        canvas = img.copy()
        if b is not None:
            x1, y1, x2, y2 = [int(v) for v in b]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        writer.write(canvas)
    writer.release()

# -------------------- main --------------------
def main() -> None:
    parser = get_parser()
    args = parser.parse_args()
    args = _merge_yaml_defaults(args, parser)   # <- merge YAML + CLI

    # boucle sur tous les modes définis (args._modes)
    for mode in args._modes:
        # 1) charge annotations Phoenix14T
        info_path = Path(args.anno_root) / f"{mode}_info.npy"
        data = np.load(info_path, allow_pickle=True).item()
        num_entries = len(data) - 1
        print(f"[INFO] {num_entries} vidéos dans {info_path.name}")

        # 2) initialise le détecteur
        det = RTMDetPersonDetector(DetectorConfig(
            cfg_path=args.cfg,
            ckpt_path=args.ckpt,
            device=args.device,
            score_thr=args.score_thr,
            enlarge_scale=args.enlarge_scale,
            ema_alpha=args.ema_alpha,
            keep_last_on_miss=args.keep_last_on_miss,
        ))

        # 3) boucle sur chaque vidéo
        out_root = Path(args.out_dir) # "data2/bboxes"
        ds_name   = Path(args.anno_root).name  # Phoenix14T
        fname = f"bbox_{Path(args.anno_root).name}"  # bbox_Phoenix14T

        smoothed_bboxes_fname = f"bbox_base_{Path(args.anno_root).name}"  # bbox_base_Phoenix14T

        analyzes_fname = f"bbox_{Path(args.anno_root).name}_analyzes"  # bbox_Phoenix14T_analyzes
        split_dir = out_root / analyzes_fname / mode    # data2/bboxes/bbox_Phoenix14T_analyzes/*mode*
        split_dir.mkdir(parents=True, exist_ok=True)

        # ---- nouveaux conteneurs globaux ----
        miss_records: List[Tuple[str, str, int, str]] = []   # (file_id, folder, frame_idx, img_path)
        # raw_disp_all: List[float] = []                       # distances centre-centre brutes(t & t-1) (px)
        # raw_vs_prev_smoothed_disp_all: List[float] = []      # distances centre-centre brutes(t) vs smoothed(t-1) (px)

        # for entry in tqdm.tqdm(data[:-1], total=num_entries, ncols=80):
        entries = [data[i] for i in range(num_entries)]  # la dernière entrée est un meta/compteur
        for entry in tqdm.tqdm(entries, total=num_entries, ncols=80):
            folder   : str = entry["folder"]      # ex : 01April_2010_Thursday_tagesschau-3902
            file_id  : str = entry["fileid"]      # ex : 01April_2010_Thursday_tagesschau-3902

            out_file  = out_root / fname / mode / f"{file_id}.npy"
            smoothed_out_file = out_root / smoothed_bboxes_fname / mode / f"{file_id}.npy"

            out_file.parent.mkdir(parents=True, exist_ok=True)
            smoothed_out_file.parent.mkdir(parents=True, exist_ok=True)


            # per-video buffers
            raw_disp_one: List[float] = []
            raw_vs_prev_smoothed_one: List[float] = []

            if out_file.exists() and smoothed_out_file.exists() and not args.overwrite:
                continue

            # 3-a) charge toutes les frames
            img_paths = get_img_list(ds_name, args.vid_root, folder)
            if len(img_paths) == 0:
                print(f"[WARN] no frames found for {folder}")
                continue

            # 3-b) détection frame-par-frame
            smoothed_bboxes, bboxes, scores = [], [], []
            det.reset()                            # nouvelle vidéo ⇒ reset EMA
            prev_raw_cxcy: Optional[Tuple[float, float]] = None

            for fidx, img_path in enumerate(img_paths):
                img = cv2.imread(str(img_path))
                bbox, sc, info = det.detect(img)
                smoothed_bbox = info["smoothed_bbox"]
                # Miss logging
                if not info["had_raw_det"]:
                    miss_records.append((file_id, folder, fidx, str(img_path)))
                else:
                    # displacement (AVANT lissage) = distance entre centres bruts successifs
                    x1, y1, x2, y2 = info["raw_bbox"]  # type: ignore[index]
                    cx = 0.5 * (float(x1) + float(x2))
                    cy = 0.5 * (float(y1) + float(y2))
                    if prev_raw_cxcy is not None:
                        dx = cx - prev_raw_cxcy[0]
                        dy = cy - prev_raw_cxcy[1]
                        # global + per-video
                        d = float(np.hypot(dx, dy))
                        # raw_disp_all.append(d)
                        raw_disp_one.append(d)
                    prev_raw_cxcy = (cx, cy)

                    # --- NEW: décalage entre RAW courant et SAVED précédent (smoothed_base précédent) ---
                    if info["prev_smoothed_bbox"] is not None:
                        px1, py1, px2, py2 = info["prev_smoothed_bbox"]  # type: ignore[index]
                        pcx = 0.5 * (float(px1) + float(px2))
                        pcy = 0.5 * (float(py1) + float(py2))
                        dx2 = cx - pcx
                        dy2 = cy - pcy
                        # global + per-video
                        c = float(np.hypot(dx2, dy2))
                        # raw_vs_prev_smoothed_disp_all.append(c)
                        raw_vs_prev_smoothed_one.append(c)

                if bbox is None:
                    bboxes.append([-1, -1, -1, -1])
                else:
                    bboxes.append(bbox.tolist())
                if smoothed_bbox is None:
                    smoothed_bboxes.append([-1, -1, -1, -1])
                else:
                    smoothed_bboxes.append(smoothed_bbox.tolist())
                scores.append(sc)

            arr = np.concatenate([np.array(bboxes), np.array(scores)[:, None]], axis=1)
            s_arr = np.concatenate([np.array(smoothed_bboxes), np.array(scores)[:, None]], axis=1)
            # shape [n_frames, 5]  -> x1,y1,x2,y2,score

            np.save(out_file, arr.astype(np.float32))
            np.save(smoothed_out_file, s_arr.astype(np.float32))

            # --- Sauvegardes par vidéo ---
            np.save(split_dir / f"{file_id}_raw_disp_px.npy",
                    np.asarray(raw_disp_one, dtype=np.float32))
            np.save(split_dir / f"{file_id}_raw_vs_prev_smoothed_disp_px.npy",
                    np.asarray(raw_vs_prev_smoothed_one, dtype=np.float32))

        # a) Misses: frames sans détection brute
        miss_csv = split_dir / "_miss_log.csv"    # data2/bboxes/bbox_Phoenix14T_analyzes/*mode*/_miss_log.csv
        if len(miss_records) > 0:
            with open(miss_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["file_id", "folder", "frame_idx", "img_path"])
                w.writerows(miss_records)
            print(f"[INFO] Miss log → {miss_csv}  (count={len(miss_records)})")
        else:
            print("[INFO] Aucun miss brut (toutes les frames avaient une bbox au-dessus du seuil).")

if __name__ == "__main__":
    main()
