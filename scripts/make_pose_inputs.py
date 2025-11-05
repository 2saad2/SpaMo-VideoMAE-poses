# scripts/make_pose_inputs.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import os, os.path as osp, glob, json
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import cv2
import tqdm
from omegaconf import OmegaConf

from utils.helpers import get_img_list
from spamo.preprocess.crop_affine import CropConfig, _expand_to_aspect, build_affine_from_xyxy, warp_and_preprocess

def _load_info_dict(info_path: str) -> Dict[int, Dict[str, Any]]:
    """Charge Phoenix14T *_info.npy comme dict[int->entry], ignore la dernière entrée (résumé)."""
    d = np.load(info_path, allow_pickle=True).item()
    # habitude Phoenix14T: la dernière clé n'est pas une int (résumé). On filtre.
    int_keys = [k for k in d.keys() if isinstance(k, (int, np.integer))]
    return {i: d[i] for i in sorted(int_keys)}

def _detect_ext(img_dir: str) -> str:
    """Devine l'extension des frames dans un dossier."""
    for ext in ("*.jpg", "*.png", "*.jpeg"):
        if glob.glob(osp.join(img_dir, ext)):
            return ext
    return "*.jpg"

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="configs/pose_inputs.yaml")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    # --- YAML
    y = OmegaConf.load(args.config)
    ds_name   = y.dataset.ds_name   # Phoenix14T
    anno_root = y.dataset.anno_root
    vid_root  = y.dataset.vid_root  # /home/nomaco/data/Datasets/Phoenix14T
    modes     = list(y.dataset.modes)

    out_root  = y.io.out_root   # /home/nomaco/data/data2/bboxes
    sm_dir_tpl = y.io.smoothed_dirname_tpl        # e.g. "bbox_base_{ds}"
    pose_tpl   = y.io.pose_dirname_tpl            # e.g. "pose_inputs_{ds}"
    sm_dir   = Path(out_root) / sm_dir_tpl.format(ds=Path(anno_root).name)  # /home/nomaco/data/data2/bboxes/bbox_base_Phoenix14T
    pose_dir = Path(out_root) / pose_tpl.format(ds=Path(anno_root).name)    # /home/nomaco/data/data2/poses/pose_inputs_Phoenix14T
    pose_dir.mkdir(parents=True, exist_ok=True)

    # --- crop/preproc config
    crop_cfg = CropConfig(
        input_size = tuple(y.crop.input_size),         # (H,W)
        pad_ratio  = float(y.crop.pad_ratio),
        border_mode= str(y.crop.border_mode).lower(),
        border_value=tuple(y.crop.border_value),
        to_rgb    = bool(y.preproc.to_rgb),
        to_float  = bool(y.preproc.to_float),
        scale_01  = bool(y.preproc.scale_01),
        mean      = tuple(y.preproc.mean),
        std       = tuple(y.preproc.std),
    )

    reuse_last_on_miss = bool(y.crop.reuse_last_on_miss)
    save_mode = str(y.save.mode)

    print(f"[CFG] input_size={crop_cfg.input_size}, pad_ratio={crop_cfg.pad_ratio}, border={crop_cfg.border_mode}")
    print(f"[IO]  smoothed_dir={sm_dir}")
    print(f"[IO]  pose_dir={pose_dir}  (save_mode={save_mode})")

    for mode in modes:
        cpt_miss = 0
        info_path = Path(anno_root) / f"{mode}_info.npy"
        entries_d = _load_info_dict(str(info_path))
        entries = [entries_d[i] for i in sorted(entries_d.keys())]
        print(f"[INFO] {len(entries)} vidéos dans {info_path.name}")

        # chemins d'entrées bboxes lissées
        sm_mode_dir = sm_dir / mode  # .../bboxes/bbox_base_Phoenix14T/dev
        if not sm_mode_dir.exists():
            raise FileNotFoundError(f"Missing smoothed dir: {sm_mode_dir}")

        # sortie par mode
        out_mode_dir = pose_dir / mode  # .../poses/pose_inputs_Phoenix14T/dev
        out_mode_dir.mkdir(parents=True, exist_ok=True)

        for e in tqdm.tqdm(entries, ncols=80):
            cpt_per_file = 0
            folder  = e["folder"]   # mode/file_id/*.png   
            file_id = e["fileid"]   # ex : 11August_2010_Wednesday_tagesschau-2

            # frames
            img_glob = get_img_list(ds_name, vid_root, folder)
            if len(img_glob) == 0:
                print(f"[WARN] no frames for {folder}")
                continue

            # bboxes lissées de base (sans enlarge) + score
            sm_path = sm_mode_dir / f"{file_id}.npy"    # .../bboxes/bbox_base_Phoenix14T/dev/11August_2010_Wednesday_tagesschau-2.npy
            if not sm_path.exists():
                print(f"[WARN] missing smoothed bboxes: {sm_path}")
                continue
            S = np.load(sm_path).astype(np.float32)   # [N,5]: x1,y1,x2,y2,score
            if S.ndim != 2 or S.shape[1] != 5:
                raise RuntimeError(f"Bad shape in {sm_path}: {S.shape}")

            # align nb frames
            Nf = min(len(img_glob), len(S))
            if (len(img_glob) != len(S)):
                print(f"[WARN] nb frames mismatch for {file_id}: {len(img_glob)} imgs vs {len(S)} bboxes → using N={Nf}")
            img_paths = img_glob[:Nf]
            S = S[:Nf]

            # fichiers de sortie
            out_npz = out_mode_dir / f"{file_id}.npz"   # .../poses/pose_inputs_Phoenix14T/dev/11August_2010_Wednesday_tagesschau-2.npz
            out_meta = out_mode_dir / f"{file_id}.json" # .../poses/pose_inputs_Phoenix14T/dev/11August_2010_Wednesday_tagesschau-2.json
            if out_npz.exists() and out_meta.exists() and not args.overwrite:
                continue

            H_out, W_out = crop_cfg.input_size
            crops_uint8: List[np.ndarray] = []
            crops_float: List[np.ndarray] = []
            M_all:   List[np.ndarray] = []
            Minv_all:List[np.ndarray] = []
            bbox_base:   List[List[float]] = []
            bbox_aspect: List[List[float]] = []
            had_pad:     List[bool] = []

            last_valid_xyxy: Optional[np.ndarray] = None

            # On lit la première image pour détecter H,W
            first = cv2.imread(img_paths[0])
            if first is None:
                print(f"[WARN] cannot read {img_paths[0]}")
                continue
            H_img, W_img = first.shape[:2]

            for p, row in zip(img_paths, S):
                x1, y1, x2, y2, sc = map(float, row)
                # VRAI miss: la détection a échoué (sentinel que tu as sauvegardé)  [-1,-1,-1,-1, sc]
                is_miss = (x1 == -1.0 and y1 == -1.0 and x2 == -1.0 and y2 == -1.0)
                # Garde-fou: bbox dégénérée
                degenerate = (x2 <= x1 + 1e-4) or (y2 <= y1 + 1e-4)

                if (is_miss or degenerate) and reuse_last_on_miss and last_valid_xyxy is not None:
                    cpt_miss += 1
                    base = last_valid_xyxy.copy()
                elif is_miss or degenerate:
                    # fallback: bbox au centre ? ici on skippe en répliquant la dernière sortie si existante
                    if len(M_all) > 0:
                        # réutiliser la dernière transform pour garder la longueur
                        if crop_cfg.to_float:
                            crops_float.append(crops_float[-1])
                        else:
                            crops_uint8.append(crops_uint8[-1])
                        M_all.append(M_all[-1])
                        Minv_all.append(Minv_all[-1])
                        bbox_base.append(bbox_base[-1])
                        bbox_aspect.append(bbox_aspect[-1])
                        had_pad.append(had_pad[-1])
                        continue
                    else:
                        # pas de bbox valide → on saute la frame
                        continue
                else:
                    base = np.array([x1, y1, x2, y2], dtype=np.float32)
                    last_valid_xyxy = base

                # expand-to-aspect (isotrope)
                x1a, y1a, x2a, y2a = _expand_to_aspect(
                    base[0], base[1], base[2], base[3],
                    target_w=W_out, target_h=H_out,
                    pad_ratio=crop_cfg.pad_ratio
                )

                # détermine s'il y aura du padding (sortie hors image)
                pad = (x1a < 0) or (y1a < 0) or (x2a > (W_img-1)) or (y2a > (H_img-1))

                # affine
                M, Minv = build_affine_from_xyxy(np.array([x1a, y1a, x2a, y2a], dtype=np.float32),
                                                 out_w=W_out, out_h=H_out)

                # warp + préproc
                img = cv2.imread(p) if p != img_paths[0] else first
                crop = warp_and_preprocess(img, M, W_out, H_out, crop_cfg)

                # accumule
                if crop_cfg.to_float:
                    crops_float.append(crop)       # 3xHxW float
                else:
                    crops_uint8.append(crop)       # HxWx3 uint8
                M_all.append(M.astype(np.float32))        # 2x3
                Minv_all.append(Minv.astype(np.float32))  # 3x3
                bbox_base.append(base.tolist())
                bbox_aspect.append([x1a, y1a, x2a, y2a])
                had_pad.append(bool(pad))

            # sauve .npz
            if save_mode == "npz_float" and crop_cfg.to_float:
                X = np.stack(crops_float, 0) if crops_float else np.empty((0,3,H_out,W_out), np.float32)
                np.savez_compressed(out_npz,
                    crops=X,
                    M=np.stack(M_all, 0),
                    Minv=np.stack(Minv_all, 0),
                    bbox_base=np.asarray(bbox_base, np.float32),
                    bbox_aspect=np.asarray(bbox_aspect, np.float32),
                    had_border_pad=np.asarray(had_pad, np.bool_)
                )
            else:
                X = np.stack(crops_uint8, 0) if crops_uint8 else np.empty((0,H_out,W_out,3), np.uint8)
                np.savez_compressed(out_npz,
                    crops_uint8=X,
                    M=np.stack(M_all, 0),
                    Minv=np.stack(Minv_all, 0),
                    bbox_base=np.asarray(bbox_base, np.float32),
                    bbox_aspect=np.asarray(bbox_aspect, np.float32),
                    had_border_pad=np.asarray(had_pad, np.bool_)
                )

            # méta lisible (json)
            meta = dict(
                file_id=file_id, folder=folder, mode=mode,
                input_size=[H_out, W_out],
                to_rgb=bool(crop_cfg.to_rgb),
                to_float=bool(crop_cfg.to_float),
                scale_01=bool(crop_cfg.scale_01),
                mean=list(crop_cfg.mean),
                std=list(crop_cfg.std),
                pad_ratio=float(crop_cfg.pad_ratio),
                border_mode=crop_cfg.border_mode
            )
            with open(out_meta, "w") as f:
                json.dump(meta, f, indent=2)

            if cpt_per_file > 0:
                print(f"[INFO] {mode}/{file_id}: re-used last bbox on {cpt_per_file} missing bboxes")
                cpt_per_file = 0
        
        if cpt_miss > 0:
            print(f"[INFO] {mode}: re-used last bbox on {cpt_miss} missing bboxes")
            cpt_miss = 0

    print("[OK] pose inputs generated.")

if __name__ == "__main__":
    main()
