# -*- coding: utf-8 -*-
from __future__ import annotations
import os, os.path as osp, glob, json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import tqdm

from omegaconf import OmegaConf
from mmpose.apis import init_model, inference_topdown
from mmpose.structures import merge_data_samples


def _merge_cli_yaml(args, y) -> Dict[str, Any]:
    """CLI > YAML : les flags CLI priment sur le YAML."""
    out = {
        "model": {
            "cfg_path":  args.cfg  or y.model.cfg_path,
            "ckpt_path": args.ckpt or y.model.ckpt_path,
            "device":    args.device or y.model.device,
        },
        "io": {
            "vid_root":        args.vid_root        or y.io.vid_root,
            "pose_inputs_dir": args.pose_inputs_dir or y.io.pose_inputs_dir,
            "out_dir":         args.out_dir         or y.io.out_dir,
            "modes":           [args.mode] if args.mode else list(y.io.modes),
        },
        "inference": {
            "save_scores":   bool(y.inference.get("save_scores", True)),
            "skip_existing": bool(getattr(y.inference, "skip_existing", True)),
        }
    }
    return out


def _collect_frames_from_meta(vid_root: Path, folder_rel: str) -> List[str]:
    """`folder_rel` peut être un dossier ou un motif (ex: train/ID/*.png)."""
    if any(ch in folder_rel for ch in "*?[]"):
        pattern = str(vid_root / folder_rel)
        fps = sorted(glob.glob(pattern))
        return fps
    else:
        img_dir = vid_root / folder_rel
        if not img_dir.exists():
            return []
        fps = sorted(glob.glob(str(img_dir / "*.png")))
        if not fps:
            fps = sorted(glob.glob(str(img_dir / "*.jpg")))
        return fps


def _to_numpy(x):
    import numpy as _np
    try:
        import torch as _torch
        if isinstance(x, _torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return _np.asarray(x)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='configs/run_pose_rtmpose_wholebody.yaml')

    # overrides éventuels (CLI > YAML)
    ap.add_argument('--cfg', help='override: config MMPose')
    ap.add_argument('--ckpt', help='override: checkpoint RTMPose whole-body')
    ap.add_argument('--vid_root', help='override: dossier des frames RAW (images originales)')
    ap.add_argument('--pose_inputs_dir', help='override: dossier .npz/.json (pose_inputs)')
    ap.add_argument('--out_dir', help='override: dossier des sorties keypoints')
    ap.add_argument('--mode', choices=['train', 'dev', 'test'], help='override: un seul split à traiter')
    ap.add_argument('--device', help='override: cuda:0 | cpu')
    args = ap.parse_args()

    # YAML
    y = OmegaConf.load(args.config)
    cfg = _merge_cli_yaml(args, y)

    # Modèle — on reproduit le "single-image" pipeline : init_model + inference_topdown(img_path)
    model = init_model(
        cfg["model"]["cfg_path"],
        cfg["model"]["ckpt_path"],
        device=cfg["model"]["device"]
    )

    # I/O
    VID_ROOT = Path(cfg["io"]["vid_root"])            # ex: .../Phoenix14T/features/fullFrame-210x260px
    IN_ROOT  = Path(cfg["io"]["pose_inputs_dir"])     # ex: .../poses/pose_inputs_Phoenix14T_256x192
    OUT_ROOT = Path(cfg["io"]["out_dir"]); OUT_ROOT.mkdir(parents=True, exist_ok=True)

    modes = cfg["io"]["modes"]
    save_scores   = bool(cfg["inference"]["save_scores"])
    skip_existing = bool(cfg["inference"]["skip_existing"])

    for mode in modes:
        in_dir  = IN_ROOT / mode
        out_dir = OUT_ROOT / mode
        out_dir.mkdir(parents=True, exist_ok=True)

        json_paths = sorted(glob.glob(osp.join(str(in_dir), "*.json")))
        assert json_paths, f"Aucun .json trouvé dans {in_dir}"

        pbar = tqdm.tqdm(json_paths, desc=f"{mode}", ncols=80)
        for pose_json in pbar:
            file_id = Path(pose_json).stem
            out_npz = out_dir / f"{file_id}_kpts.npz"
            if skip_existing and out_npz.exists():
                continue

            # meta → retrouver le dossier ou motif des frames
            with open(pose_json, "r") as f:
                meta = json.load(f)
            folder_rel = meta.get("folder", None)
            if not folder_rel:
                pbar.set_postfix_str(f"folder manquant pour {file_id}")
                continue

            frame_paths = _collect_frames_from_meta(VID_ROOT, folder_rel)
            if not frame_paths:
                pbar.set_postfix_str(f"Aucune frame via meta: {folder_rel}")
                continue

            # Boucle frames — EXACTEMENT comme ton script single-image :
            # on appelle inference_topdown(model, frame_path) (avec chemin de l'image, pas ndarray)
            KPTS, SCORES = [], []
            K_ref = None

            for fp in frame_paths:
                try:
                    batch_results = inference_topdown(model, fp)  # <--- même appel que le script single-image
                    res = merge_data_samples(batch_results)
                except Exception as e:
                    # frame illisible / erreur ponctuelle : on met NaN pour garder la longueur
                    if K_ref is None:
                        # au pire 133 (COCO-WholeBody) si on ne sait pas encore
                        K_ref = int(getattr(model.head, 'num_keypoints', 133))
                    KPTS.append(np.full((K_ref, 2), np.nan, dtype=np.float32))
                    SCORES.append(np.zeros((K_ref,), dtype=np.float32))
                    continue

                inst = res.pred_instances

                # Si le détecteur remonte plusieurs personnes, on prend la top-1 (score bbox le plus élevé) si dispo
                order = None
                if hasattr(inst, "bbox_scores"):
                    order = np.argsort(-_to_numpy(inst.bbox_scores).reshape(-1))
                elif hasattr(inst, "scores"):
                    # fallback : parfois 'scores' est un score global par instance
                    s = inst.scores
                    s_np = _to_numpy(s).reshape(-1) if s is not None else None
                    if s_np is not None:
                        order = np.argsort(-s_np)

                if order is None:
                    # pas d'ordre → on prend l'instance 0 si elle existe
                    sel = 0 if len(inst) > 0 else None
                else:
                    sel = int(order[0]) if len(order) > 0 else None

                if sel is None or len(inst.keypoints) == 0:
                    if K_ref is None:
                        K_ref = int(getattr(model.head, 'num_keypoints', 133))
                    KPTS.append(np.full((K_ref, 2), np.nan, dtype=np.float32))
                    SCORES.append(np.zeros((K_ref,), dtype=np.float32))
                    continue

                # keypoints (K,2)
                k = inst.keypoints[sel]
                k_np = _to_numpy(k).astype(np.float32)
                if k_np.ndim == 3 and k_np.shape[0] == 1:
                    k_np = k_np[0]  # (K,2)

                # scores (K,)
                s_obj = getattr(inst, 'scores', None)
                if s_obj is None:
                    s_obj = getattr(inst, 'keypoint_scores', None)
                if s_obj is None:
                    s_np = np.ones((k_np.shape[0],), dtype=np.float32)
                else:
                    s = s_obj[sel]
                    s_np = _to_numpy(s).astype(np.float32)
                    if s_np.ndim == 2 and s_np.shape[0] == 1:
                        s_np = s_np[0]

                if K_ref is None:
                    K_ref = k_np.shape[0]

                KPTS.append(k_np)
                SCORES.append(s_np)

            # empilement & sauvegarde
            if KPTS:
                KPTS = np.stack(KPTS, axis=0)  # (N,K,2)
            else:
                K = int(getattr(model.head, 'num_keypoints', 133))
                KPTS = np.empty((0, K, 2), np.float32)

            out_dict = dict(keypoints=KPTS)

            if save_scores:
                if SCORES:
                    SCORES = np.stack(SCORES, axis=0)  # (N,K)
                else:
                    SCORES = np.empty((0, KPTS.shape[1] if KPTS.ndim == 3 else 133), np.float32)
                out_dict["scores"] = SCORES

            np.savez_compressed(out_npz, **out_dict)

    print("[OK] Keypoints extraits (top-down, détecteur interne) pour tous les splits.")


if __name__ == "__main__":
    main()
