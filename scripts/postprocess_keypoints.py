# -*- coding: utf-8 -*-
from __future__ import annotations
import os, os.path as osp, glob
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np
import tqdm
from omegaconf import OmegaConf

EPS = 1e-6

# ----------------------------
# One-Euro filter (2D support)
# ----------------------------
class OneEuroFilter1D:
    """
    Implémentation One-Euro filter en 1D (https://cristal.univ-lille.fr/~casiez/1euro/OneEuroFilter.pdf)
    Paramètres:
      min_cutoff : fréquence de coupure basse (Hz) -> plus grand = réagit plus vite (moins lissé)
      beta       : contrôle la sensibilité à la vitesse
      d_cutoff   : fréquence de coupure pour le filtre dérivé
      fps        : fréquence d'échantillonnage (images/s)
    """
    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float, fps: float):
        self.min_cutoff = float(min_cutoff)
        self.beta       = float(beta)
        self.d_cutoff   = float(d_cutoff)
        self.dt         = 1.0 / float(max(fps, 1e-3))

        self._x_prev = None
        self._dx_prev = 0.0
        self._initialized = False

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float) -> float:
        if not self._initialized:
            self._initialized = True
            self._x_prev = float(x)
            return float(x)

        # dérivée non lissée
        dx = (x - self._x_prev) / self.dt

        # lissage de la dérivée
        alpha_d = self._alpha(self.d_cutoff, self.dt)
        dx_hat = alpha_d * dx + (1 - alpha_d) * self._dx_prev

        # cutoff adaptatif
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        alpha  = self._alpha(cutoff, self.dt)

        # lissage de x
        x_hat = alpha * x + (1 - alpha) * self._x_prev

        # état
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return float(x_hat)


class OneEuroFilter2D:
    """Deux One-Euro 1D indépendants pour (x,y)."""
    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float, fps: float):
        self.fx = OneEuroFilter1D(min_cutoff, beta, d_cutoff, fps)
        self.fy = OneEuroFilter1D(min_cutoff, beta, d_cutoff, fps)

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        x, y = float(xy[0]), float(xy[1])
        return np.array([self.fx(x), self.fy(y)], dtype=np.float32)


# ------------------------------------------------------
# Utils : épaules (WB-133 ~ indices COCO: L=5, R=6)
# ------------------------------------------------------
def _shoulder_indices(kpt_format: str = "wb133") -> Tuple[int, int]:
    # Pour COCO(-WholeBody), le torse 17 conserve les indices COCO: L-shoulder=5, R-shoulder=6
    # Si tu utilises un autre ordre, adapte ici.
    return 5, 6


def _is_valid_xy(p: np.ndarray) -> bool:
    # point valide s'il n'y a pas de NaN/Inf
    return np.isfinite(p).all()


# ------------------------------------------------------
# Estimation c_t (centre) et s_t (échelle) par épaules
# ------------------------------------------------------
def estimate_center_scale_from_shoulders(
    kpts_px: np.ndarray,  # (N,K,2) en pixels
    scores: Optional[np.ndarray] = None,  # (N,K)
    l_idx: int = 5,
    r_idx: int = 6
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Retourne:
      center_raw: (N,2)
      scale_raw : (N,)
    Si une frame n'a pas d'épaules valides, on propage la dernière valeur connue.
    """
    N = kpts_px.shape[0]
    center = np.full((N, 2), np.nan, dtype=np.float32)
    scale  = np.full((N,),    np.nan, dtype=np.float32)

    for t in range(N):
        L = kpts_px[t, l_idx]
        R = kpts_px[t, r_idx]
        if _is_valid_xy(L) and _is_valid_xy(R):
            c = 0.5 * (L + R)
            s = float(np.linalg.norm(R - L))
            # éviter les échelles quasi-nulles
            if s < 1.0:
                s = 1.0
            center[t] = c
            scale[t]  = s

    # Fallback: propager vers l'avant puis l'arrière les valeurs valides
    # forward fill
    last_c, last_s = None, None
    for t in range(N):
        if np.isfinite(center[t]).all() and np.isfinite(scale[t]):
            last_c, last_s = center[t], scale[t]
        elif last_c is not None:
            center[t] = last_c
            scale[t]  = last_s

    # backward fill
    last_c, last_s = None, None
    for t in range(N-1, -1, -1):
        if not (np.isfinite(center[t]).all() and np.isfinite(scale[t])):
            if last_c is not None:
                center[t] = last_c
                scale[t]  = last_s
        else:
            last_c, last_s = center[t], scale[t]

    # si tout est NaN (séquence vide/ratée), mettre centre=0, scale=1 par sécurité
    if not np.isfinite(center).all():
        center[~np.isfinite(center)] = 0.0
    if not np.isfinite(scale).all():
        scale[~np.isfinite(scale)] = 1.0

    return center, scale


# -----------------------------------------
# EMA simple pour center_t (2D) et scale_t
# -----------------------------------------
def ema_filter_1d(x: np.ndarray, alpha: float) -> np.ndarray:
    """EMA 1D sur un vecteur (N,)."""
    y = np.empty_like(x, dtype=np.float32)
    if len(x) == 0:
        return y
    y[0] = x[0]
    a = float(np.clip(alpha, 0.0, 1.0))
    for t in range(1, len(x)):
        y[t] = a * x[t] + (1 - a) * y[t-1]
    return y


def ema_filter_2d(xy: np.ndarray, alpha: float) -> np.ndarray:
    """EMA indépendant sur X et Y pour (N,2)."""
    out = np.empty_like(xy, dtype=np.float32)
    out[:, 0] = ema_filter_1d(xy[:, 0], alpha)
    out[:, 1] = ema_filter_1d(xy[:, 1], alpha)
    return out


# ---------------------------------------------------------
# Pipeline par fichier : postprocess d'un *_kpts.npz donné
# ---------------------------------------------------------
def process_sequence(
    in_npz: Path,
    out_npz: Path,
    cfg: Dict[str, Any]
):
    Z = np.load(in_npz)
    if "keypoints" not in Z:
        raise RuntimeError(f"'keypoints' absent dans {in_npz}")
    kpts_px = Z["keypoints"].astype(np.float32)   # (N,K,2) coords image (pixels)
    scores  = Z["scores"].astype(np.float32) if "scores" in Z else None   # (N,K)

    N, K = kpts_px.shape[0], kpts_px.shape[1]
    if K < 7:
        raise RuntimeError(f"Nb de keypoints inattendu ({K}) pour {in_npz} (attendu ~133).")

    # 1) centre & échelle bruts (épaules)
    lid, rid = _shoulder_indices()
    c_raw, s_raw = estimate_center_scale_from_shoulders(kpts_px, scores, lid, rid)

    # 2) lissage EMA global (centre/échelle) en pixels
    a_center = float(cfg["smoothing"]["ema_center_alpha"])
    a_scale  = float(cfg["smoothing"]["ema_scale_alpha"])
    c_smooth = ema_filter_2d(c_raw, a_center)     # (N,2)
    s_smooth = ema_filter_1d(s_raw, a_scale)      # (N,)

    # 3) normalisation par frame
    s_safe = np.maximum(s_smooth, 1.0).reshape(N, 1, 1)  # éviter division nul
    c_exp  = c_smooth.reshape(N, 1, 2)
    kpts_norm = (kpts_px - c_exp) / s_safe              # (N,K,2)

    # 4) One-Euro score-aware par joint en espace normalisé
    fps          = float(cfg["smoothing"]["fps"])
    mincut_min   = float(cfg["oneeuro"]["min_cutoff_min"])
    mincut_max   = float(cfg["oneeuro"]["min_cutoff_max"])
    beta         = float(cfg["oneeuro"]["beta"])
    dcutoff      = float(cfg["oneeuro"]["d_cutoff"])

    # préparation filtres par joint
    filters = [OneEuroFilter2D(mincut_max, beta, dcutoff, fps) for _ in range(K)]
    kpts_filt_norm = np.empty_like(kpts_norm)

    # si pas de scores, prendre 1.0 partout
    if scores is None:
        scores = np.ones((N, K), dtype=np.float32)

    for t in range(N):
        for k in range(K):
            p = kpts_norm[t, k]
            if not np.isfinite(p).all():
                # garde NaN si invalide
                kpts_filt_norm[t, k] = p
                continue
            sc = float(np.clip(scores[t, k], 0.0, 1.0))
            # mapping score -> min_cutoff (grand score => cutoff haut => réaction rapide => moins de lissage)
            min_cutoff_eff = mincut_min + (mincut_max - mincut_min) * sc
            # Mettre à jour dynamiquement le min_cutoff (on change les internes 1D)
            filters[k].fx.min_cutoff = min_cutoff_eff
            filters[k].fy.min_cutoff = min_cutoff_eff

            kpts_filt_norm[t, k] = filters[k](p)

    # 5) (optionnel) Reprojection en pixels
    if bool(cfg["output"]["save_reprojected_px"]):
        kpts_filt_px = kpts_filt_norm * s_safe + c_exp   # (N,K,2)
    else:
        kpts_filt_px = None

    # 6) Sauvegarde
    out_dict = dict(
        keypoints_px_raw=kpts_px,              # (N,K,2) BRUTS en pixels
        center_raw=c_raw,                      # (N,2)
        scale_raw=s_raw,                       # (N,)
        center_smooth=c_smooth,                # (N,2)
        scale_smooth=s_smooth,                 # (N,)
        keypoints_norm=kpts_norm,              # (N,K,2) normalisés
        keypoints_norm_filt=kpts_filt_norm,    # (N,K,2) normalisés + OneEuro
        scores=scores,                         # (N,K)
        meta=dict(
            shoulder_indices=[lid, rid],
            ema_center_alpha=a_center,
            ema_scale_alpha=a_scale,
            fps=fps,
            oneeuro=dict(
                min_cutoff_min=mincut_min,
                min_cutoff_max=mincut_max,
                beta=beta,
                d_cutoff=dcutoff
            )
        )
    )
    if kpts_filt_px is not None:
        out_dict["keypoints_px_filt"] = kpts_filt_px.astype(np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **out_dict)


# -----------------------------------------
# Parcours des splits et des fichiers .npz
# -----------------------------------------
def _merge_cli_yaml(args, y) -> Dict[str, Any]:
    # CLI > YAML
    out = {
        "io": {
            "in_root":  args.in_root  or y.io.in_root,
            "out_root": args.out_root or y.io.out_root,
            "modes":    [args.mode] if args.mode else list(y.io.modes),
            "pattern":  args.pattern  or y.io.get("pattern", "*_kpts.npz"),
        },
        "smoothing": {
            "fps":                float(args.fps) if args.fps is not None else float(y.smoothing.fps),
            "ema_center_alpha":   float(y.smoothing.get("ema_center_alpha", 0.2)),
            "ema_scale_alpha":    float(y.smoothing.get("ema_scale_alpha", 0.2)),
        },
        "oneeuro": {
            "min_cutoff_min": float(y.oneeuro.get("min_cutoff_min", 0.2)),
            "min_cutoff_max": float(y.oneeuro.get("min_cutoff_max", 1.5)),
            "beta":           float(y.oneeuro.get("beta", 0.0)),
            "d_cutoff":       float(y.oneeuro.get("d_cutoff", 1.0)),
        },
        "output": {
            "suffix": y.output.get("suffix", "_post"),
            "save_reprojected_px": bool(y.output.get("save_reprojected_px", True)),
            "skip_existing": bool(y.output.get("skip_existing", True)),
        }
    }
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser("Postprocess keypoints: EMA(center/scale) + normalize + OneEuro per joint")
    ap.add_argument("--config", required=True, help="configs/postprocess_keypoints.yaml")
    ap.add_argument("--in_root", help="override: racine d'entrée (contient train/dev/test)")
    ap.add_argument("--out_root", help="override: racine de sortie")
    ap.add_argument("--mode", choices=["train","dev","test"], help="un seul split")
    ap.add_argument("--pattern", help="motif fichiers (défaut: *_kpts.npz)")
    ap.add_argument("--fps", type=float, help="override FPS")
    args = ap.parse_args()

    y = OmegaConf.load(args.config)
    cfg = _merge_cli_yaml(args, y)

    in_root  = Path(cfg["io"]["in_root"])
    out_root = Path(cfg["io"]["out_root"])
    modes    = cfg["io"]["modes"]
    pattern  = cfg["io"]["pattern"]

    suffix   = cfg["output"]["suffix"]
    skip     = cfg["output"]["skip_existing"]

    for mode in modes:
        in_dir  = in_root / mode
        out_dir = out_root / mode
        out_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(glob.glob(osp.join(str(in_dir), pattern)))
        assert files, f"Aucun fichier pour {in_dir}/{pattern}"

        pbar = tqdm.tqdm(files, desc=f"{mode}", ncols=88)
        for f in pbar:
            base = Path(f).stem  # ex: FILEID_kpts
            # remplace seulement le suffixe terminal "_kpts" s'il existe, sinon ajoute suffix
            if base.endswith("_kpts"):
                out_name = base.replace("_kpts", suffix) + ".npz"
            else:
                out_name = base + suffix + ".npz"

            out_npz = out_dir / out_name
            if skip and out_npz.exists():
                continue

            try:
                process_sequence(Path(f), out_npz, cfg)
            except Exception as e:
                pbar.set_postfix_str(f"ERR: {Path(f).name} -> {e}")

    print("[OK] Postprocess terminé.")


if __name__ == "__main__":
    main()
