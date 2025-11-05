# -*- coding: utf-8 -*-
from __future__ import annotations
import os, os.path as osp, glob, traceback
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional, Dict
import numpy as np
import tqdm


# ------------- Config utilisateur -------------
@dataclass
class Cfg:
    # Dossier qui contient les fichiers *_post.npz (après normalisation/smoothing)
    # in_root: str  = "/home/nomaco/data/data2/keypoints/rtmpose_wholebody_post"
    in_root:  str = "/home/nomaco/data/data2/keypoints/how2sign_wb_post"
    # Dossier où écrire les fichiers *_feat.npz (features motion)
    # out_root: str = "/home/nomaco/data/data2/keypoints/rtmpose_wholebody_feats"
    out_root: str = "/home/nomaco/data/data2/keypoints/how2sign_wb_feats"
    splits: Tuple[str, ...] = ("train", "dev", "test")

    # Interpolation courte (en frames) pour combler NaN dans (x,y) normalisés
    max_gap: int = 2

    # Lissage EMA (facultatif) pour vitesses/accélérations. Mettre à 0 pour désactiver.
    ema_alpha_vel: float = 0.2
    ema_alpha_acc: float = 0.2

    # Conversion en unités physiques (optionnel) : v -> /s, a -> /s^2
    # Si fps=None, on laisse “par frame”.
    fps: Optional[float] = 24.0

    # Seuil pour valider un point (utilisé dans valid_mask)
    # Si > 0, on applique ce seuil sur la confiance lissée (si dispo), sinon sur scores bruts.
    score_thr: float = 0.0  # 0 => ignore le score dans l’interpolation/valid_mask

    # ===== Nouveauté : lissage des scores -> 'confidence' =====
    # Appliquer une médiane 3 (anti-spike) avant l'EMA ?
    apply_median3_conf: bool = True
    # EMA des scores (confiance). 0 => désactivé (on garde scores bruts)
    ema_alpha_conf: float = 0.2
# -------------------------------------------------------------

CFG = Cfg()


def _load_post_npz(path: Path) -> Dict[str, np.ndarray]:
    """
    Charge un *_post.npz (avec allow_pickle=True pour accepter un éventuel champ 'meta' picklé).
    Retourne un dict {clé: array}.
    """
    Z = np.load(path, allow_pickle=True)
    return {k: Z[k] for k in Z.files}


def _ensure_keypoints_norm(D: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Retourne (keypoints_norm [T,K,2], scores [T,K] ou None).

    Priorité :
      1) 'keypoints_norm_filt' (si présent, déjà normalisé + filtré)
      2) 'keypoints_norm'
      3) Fallback : normaliser depuis pixels + centre/échelle (différents noms possibles)

    Noms gérés d'après tes fichiers:
      - pixels: 'keypoints_filt_px' | 'keypoints_px' | 'keypoints_px_raw'
      - centre: 'center_s' | 'center_smooth' | 'center_raw'
      - échelle: 'scale_s' | 'scale_smooth' | 'scale_raw'
    """
    scores = D.get("scores", None)
    if scores is not None:
        scores = scores.astype(np.float32)

    # 1) Coordonnées normalisées filtrées (meilleur choix si dispo)
    if "keypoints_norm_filt" in D:
        return D["keypoints_norm_filt"].astype(np.float32), scores

    # 2) Coordonnées normalisées brutes
    if "keypoints_norm" in D:
        return D["keypoints_norm"].astype(np.float32), scores

    # 3) Fallback: normaliser depuis pixels + centre/échelle
    kp_px = D.get("keypoints_filt_px", D.get("keypoints_px", D.get("keypoints_px_raw", None)))
    center = D.get("center_s", D.get("center_smooth", D.get("center_raw", None)))
    scale  = D.get("scale_s",  D.get("scale_smooth",  D.get("scale_raw",  None)))

    if kp_px is None or center is None or scale is None:
        raise RuntimeError("Introuvable: (keypoints_norm_filt | keypoints_norm) "
                           "ni combinaison (keypoints_*_px, center_*, scale_*).")

    kp_px  = kp_px.astype(np.float32)              # (T,K,2)
    center = center.astype(np.float32)             # (T,2)
    scale  = scale.astype(np.float32).reshape(-1)  # (T,)

    s = np.clip(scale, 1e-6, None)[:, None, None]  # (T,1,1)
    c = center[:, None, :]                         # (T,1,2)
    kp_norm = (kp_px - c) / s                      # (T,K,2)

    return kp_norm.astype(np.float32), scores


def _interpolate_short_gaps(X: np.ndarray, valid: np.ndarray, max_gap: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remplit par interpolation linéaire les gaps de NaN dont la longueur <= max_gap (indépendant par (K,dim)).
    X : (T,K,2) avec NaN possibles
    valid : (T,K) bool initial (ex: non-NaN & score>=thr)
    Retour : (X_filled, valid_new)
    """
    T, K, C = X.shape
    Xf = X.copy()
    V = valid.copy()

    for k in range(K):
        for d in range(C):
            x = Xf[:, k, d]
            mask = ~np.isnan(x)
            if mask.all():
                continue

            # segments consécutifs de NaN
            start = None
            for t in range(T + 1):
                is_nan = (t < T) and (~mask[t])
                if is_nan and start is None:
                    start = t
                if (start is not None) and ((t == T) or mask[t]):
                    end = t - 1
                    gap_len = end - start + 1
                    left = start - 1
                    right = t
                    if gap_len <= max_gap and left >= 0 and right < T and mask[left] and mask[right]:
                        xl, xr = x[left], x[right]
                        for g, tt in enumerate(range(start, end + 1), start=1):
                            r = g / (gap_len + 1)
                            x[tt] = (1 - r) * xl + r * xr
                            V[tt, k] = True
                    start = None

            Xf[:, k, d] = x
    return Xf, V


def _central_diff(X: np.ndarray) -> np.ndarray:
    """
    Différence centrale 1D sur l'axe temporel (bords en forward/backward).
    X: (T,K,C) -> dX: (T,K,C)
    """
    T = X.shape[0]
    d = np.empty_like(X)
    if T <= 1:
        d[:] = 0
        return d
    d[1:-1] = (X[2:] - X[:-2]) * 0.5
    d[0] = (X[1] - X[0])
    d[-1] = (X[-1] - X[-2])
    return d


def _ema(Y: np.ndarray, alpha: float) -> np.ndarray:
    """EMA sur l’axe T, Y: (T, ...). alpha=0 => Y"""
    if alpha <= 0.0:
        return Y
    out = np.empty_like(Y)
    out[0] = Y[0]
    for t in range(1, Y.shape[0]):
        out[t] = alpha * Y[t] + (1.0 - alpha) * out[t - 1]
    return out


def _median3_time(Y: np.ndarray) -> np.ndarray:
    """
    Médiane temporelle fenêtre 3, indépendante par (K,dim).
    Y: (T, ...) -> même shape
    """
    T = Y.shape[0]
    if T < 3:
        return Y.copy()
    out = Y.copy()
    # bords: copie
    out[0]  = Y[0]
    out[-1] = Y[-1]
    # intérieur: médiane de (t-1, t, t+1)
    triplets = np.stack([Y[:-2], Y[1:-1], Y[2:]], axis=0)   # (3, T-2, ...)
    out[1:-1] = np.median(triplets, axis=0)
    return out


def _scale_per_second(X: np.ndarray, fps: Optional[float], order: int) -> np.ndarray:
    """
    Convertit d/dt en unités /s, d2/dt2 en /s^2 si fps fourni.
    order=1 -> * fps ; order=2 -> * (fps**2)
    """
    if fps is None:
        return X
    factor = (fps if order == 1 else (fps * fps))
    return X * factor


def process_file(in_path: Path, out_path: Path, cfg: Cfg):
    D = _load_post_npz(in_path)
    kp_norm, scores = _ensure_keypoints_norm(D)   # (T,K,2), (T,K|None)

    # FPS : priorité au meta.fps si dispo
    fps = cfg.fps
    if "meta" in D:
        try:
            m = D["meta"].item()  # souvent un dict picklé
            if isinstance(m, dict) and "fps" in m and m["fps"]:
                fps = float(m["fps"])
        except Exception:
            pass

    T, K, _ = kp_norm.shape

    # -------- Confiance (scores lissés) --------
    confidence = None
    if scores is not None:
        s = np.clip(scores.astype(np.float32), 0.0, 1.0)          # sécurité
        if cfg.apply_median3_conf:
            s = _median3_time(s)                                  # anti-spikes
        confidence = _ema(s, cfg.ema_alpha_conf)                  # lissage léger
        confidence = np.clip(confidence, 0.0, 1.0).astype(np.float32)

    # valid init: non-NaN
    valid = ~np.isnan(kp_norm[..., 0]) & ~np.isnan(kp_norm[..., 1])
    # si on utilise un seuil, on l’applique à la confiance si dispo, sinon aux scores bruts
    if cfg.score_thr > 0:
        score_source = confidence if confidence is not None else scores
        if score_source is not None:
            valid = valid & (score_source >= cfg.score_thr)

    # interpolation courte
    kp_filled, valid2 = _interpolate_short_gaps(kp_norm, valid, cfg.max_gap)

    # vitesse / accélération (diff. centrale)
    vel = _central_diff(kp_filled)   # (T,K,2) par frame
    acc = _central_diff(vel)         # (T,K,2) par frame^2

    # lissage EMA optionnel
    vel = _ema(vel, cfg.ema_alpha_vel)
    acc = _ema(acc, cfg.ema_alpha_acc)

    # conversion en /s et /s^2 si fps donné
    vel = _scale_per_second(vel, fps, order=1)
    acc = _scale_per_second(acc, fps, order=2)

    # --- sortie ---
    out = dict(
        keypoints_norm = kp_filled.astype(np.float32),
        vel_norm       = vel.astype(np.float32),
        acc_norm       = acc.astype(np.float32),
        valid_mask     = valid2.astype(np.bool_)
    )
    if scores is not None:
        out["scores"] = np.clip(scores, 0.0, 1.0).astype(np.float32)  # bruts (trace)
    if confidence is not None:
        out["confidence"] = confidence  # scores lissés (utilisation recommandée)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)


def main():
    cfg = CFG
    for split in cfg.splits:
        in_dir  = Path(cfg.in_root)  / split
        out_dir = Path(cfg.out_root) / split
        npzs = sorted(glob.glob(osp.join(str(in_dir), "*_post.npz")))
        assert npzs, f"Aucun *_post.npz dans {in_dir}"
        pbar = tqdm.tqdm(npzs, desc=f"{split}", ncols=100)
        for p in pbar:
            p = Path(p)
            out_path = out_dir / p.name.replace("_post.npz", "_feat.npz")
            if out_path.exists():
                continue
            try:
                process_file(p, out_path, cfg)
            except Exception as e:
                # Affiche la raison du skip + trace pour debug
                pbar.set_postfix_str(f"skip {p.stem}: {e}")
                traceback.print_exc()


if __name__ == "__main__":
    main()
