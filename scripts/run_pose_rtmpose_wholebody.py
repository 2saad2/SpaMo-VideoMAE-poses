# scripts/run_pose_rtmpose_wholebody.py
from __future__ import annotations
import os, os.path as osp, glob
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import numpy as np
import torch
import tqdm

from mmengine.config import Config
from mmengine.runner import load_checkpoint
from mmengine.structures import InstanceData
from mmpose.models import build_pose_estimator
from omegaconf import OmegaConf
from mmpose.utils import register_all_modules
from mmpose.structures import PoseDataSample

def load_model(cfg_path: str, ckpt_path: str, device: str = 'cuda:0'):
    """Charge le modèle RTMPose whole-body (MMPose)."""
    # 1) Enregistrer toutes les classes MMPose dans les registres mmengine
    #    et fixer le default_scope='mmpose'
    register_all_modules(init_default_scope=True)

    # 2) Charger la config
    cfg = Config.fromfile(cfg_path)

    # Sécurité: si le default_scope n'est pas défini dans la base, on le force
    if not hasattr(cfg, 'default_scope') or cfg.default_scope is None:
        cfg.default_scope = 'mmpose'

    # 3) Construire le modèle à partir de la config
    model = build_pose_estimator(cfg.model)
    model.cfg = cfg  # requis pour mode='tensor'

    # 3) Construire le modèle à partir de la config
    _ = load_checkpoint(model, ckpt_path, map_location='cpu')
    model.to(device).eval()
    return model

# @torch.no_grad()
# def forward_heatmaps(model, x: torch.Tensor) -> torch.Tensor:
#     """Forward en mode tensor → retourne les heatmaps (logits le plus souvent)."""
#     out = model(x, data_samples=None, mode='tensor')
#     if isinstance(out, (list, tuple)):
#         out = out[0]    # the first element is the heatmaps tensor
#     return out  # shape (N, K, hH, hW)

# def decode_argmax(hm: torch.Tensor) -> torch.Tensor:
#     """Argmax spatial par carte (sur la grille heatmap)."""
#     N, K, hH, hW = hm.shape
#     flat = hm.reshape(N, K, -1)
#     idx = flat.argmax(dim=-1)
#     y = (idx // hW).float()
#     x = (idx %  hW).float()
#     return torch.stack([x, y], dim=-1)  # (N,K,2) en coords heatmap

# def hm_to_crop(coords_hm: torch.Tensor, crop_size: Tuple[int,int], hm_size: Tuple[int,int]) -> torch.Tensor:
#     """Recalage des coords heatmap → coords dans l'entrée recadrée (W_in,H_in)."""
#     W_in, H_in = crop_size
#     hW, hH = hm_size
#     sx = float(W_in) / float(hW)
#     sy = float(H_in) / float(hH)
#     return torch.stack([coords_hm[..., 0] * sx, coords_hm[..., 1] * sy], dim=-1)    # (N,K,2) en coords crop (N,K,2) (entre 0 et W_in ou H_in), N est le nbr de frames de la vidéo courante !

@torch.no_grad()
def forward_tensor(model, x: torch.Tensor):
    """Retourne soit (simcc_x, simcc_y) [SimCC], soit un tensor 4D [heatmaps]."""
    return model(x, data_samples=None, mode='tensor')

def decode_simcc(simcc_x: torch.Tensor, simcc_y: torch.Tensor,
                 W_in: int, H_in: int):
    """
    simcc_x: (N,K,Wx), simcc_y: (N,K,Wy)
    Retourne:
      coords_crop: (N,K,2) en pixels du crop (W_in,H_in)
      scores:      (N,K)   confiance (moyenne des max softmax des deux axes)
    """
    # argmax par axe
    idx_x = simcc_x.argmax(dim=-1).float()  # (N,K)
    idx_y = simcc_y.argmax(dim=-1).float()  # (N,K)

    # mise à l’échelle indices -> pixels crop
    sx = float(W_in) / float(simcc_x.size(-1))
    sy = float(H_in) / float(simcc_y.size(-1))
    x = idx_x * sx
    y = idx_y * sy
    coords = torch.stack([x, y], dim=-1)    # (N,K,2)

    # score simple : max softmax sur chaque axe, puis moyenne
    px = simcc_x.softmax(dim=-1).amax(dim=-1)  # (N,K)
    py = simcc_y.softmax(dim=-1).amax(dim=-1)  # (N,K)
    scores = 0.5 * (px + py)    # moyenne arithmétique

    return coords, scores  # (N,K,2), (N,K)

def decode_heatmap_argmax(hm: torch.Tensor, W_in: int, H_in: int):
    """
    hm: (N,K,hH,hW). Retourne coords (N,K,2) en pixels du crop + scores (N,K).
    """
    N, K, hH, hW = hm.shape
    flat = hm.reshape(N, K, -1)
    idx = flat.argmax(dim=-1)    # (N,K)
    y = (idx // hW).float()
    x = (idx %  hW).float()

    # mise à l’échelle hmap -> pixels crop
    sx = float(W_in) / float(hW)
    sy = float(H_in) / float(hH)
    x = x * sx
    y = y * sy
    coords = torch.stack([x, y], dim=-1)        # (N,K,2)

    # score: proba au pixel max (softmax spatial)
    probs  = flat.softmax(dim=-1)
    scores = probs.gather(-1, idx.unsqueeze(-1)).squeeze(-1)  # (N,K)

    return coords, scores






def apply_Minv(coords_crop: np.ndarray, Minv: np.ndarray) -> np.ndarray:
    """Reprojection des coords du crop vers l'image d'origine via Minv (homographie affine)."""
    K = coords_crop.shape[0]
    P = np.concatenate([coords_crop.astype(np.float32), np.ones((K,1), np.float32)], axis=1)  # (K,3)
    Q = (Minv @ P.T).T
    return Q[:, :2] / Q[:, 2:3] # (x,y) en coords image (K,2)

def batched_idx(n, bs): # génère des slices pour découper n (nombre de frames de la vidéo courante) en batchs de taille bs
    i = 0
    while i < n:
        j = min(i+bs, n)
        yield slice(i, j)
        i = j

# def activate_heatmaps(hm: torch.Tensor, activation: str) -> torch.Tensor:
#     """Active les heatmaps pour scoring.
#     - 'none'    : retourne hm (logits)
#     - 'sigmoid' : probas indépendantes par pixel (recommandé pour RTMPose)
#     """
#     act = activation.lower()
#     if act == 'none':
#         return hm
#     elif act == 'sigmoid':
#         return torch.sigmoid(hm)
#     else:
#         raise ValueError(f"activation inconnue: {activation}")

# def scores_from_heatmaps(hm: torch.Tensor, activation: str) -> torch.Tensor:
#     """Score par kp = max spatial sur la heatmap (après activation si demandée).
#     Retourne un tensor (N, K) dans [0,1] si activation='sigmoid'."""
#     hm_act = activate_heatmaps(hm, activation)
#     # max spatial
#     return hm_act.amax(dim=(-2, -1))  # (N,K)

def _merge_cli_yaml(args, y) -> Dict[str, Any]:
    """CLI > YAML : flags CLI priment, sinon YAML."""
    out = {
        "model": {
            "cfg_path":  args.cfg  or y.model.cfg_path,
            "ckpt_path": args.ckpt or y.model.ckpt_path,
            "device":    args.device or y.model.device,
        },
        "io": {
            "pose_inputs_dir": args.pose_inputs_dir or y.io.pose_inputs_dir,
            "out_dir":         args.out_dir        or y.io.out_dir,
            "modes":           [args.mode] if args.mode else list(y.io.modes),
        },
        "inference": {
            "batch_size":        args.batch_size if args.batch_size is not None else int(y.inference.batch_size),
            "save_heatmaps":     bool(y.inference.get("save_heatmaps", False)),
            "save_scores":       bool(y.inference.get("save_scores", True)),
            "heatmap_activation": str(y.inference.get("heatmap_activation", "sigmoid")),
        }
    }
    return out

# def _to_numpy(x):
#     import numpy as _np
#     import torch as _torch
#     if isinstance(x, _torch.Tensor):
#         return x.detach().cpu().numpy()
#     return _np.asarray(x)

# 
@torch.no_grad()
def run_batch_predict(model, x_np, bbox_aspect_np, img_h, img_w, device='cuda:0'):
    """
    x_np            : (n,3,H,W) provenant de tes .npz  ->  (img/255 - mean01)/std01  (CHW, RGB)
    bbox_aspect_np : (n,4) pour le batch (x1a,y1a,x2a,y2a) la box AFTER expand-to-aspect (celle qui a servi à l’affine)
    img_h,img_w     : taille du CROP (H,W) = (256,192)
    Retour :
      kpts_crop : (n,K,2)  coords pixels dans le CROP
      scores_np : (n,K)
    """
    x = torch.from_numpy(x_np).to(device, non_blocking=True).float()   # (n,3,H,W)

    # 1) dé-normaliser -> img/255
    mean01 = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1,3,1,1)
    std01  = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1,3,1,1)
    x01 = x * std01 + mean01

    # 2) normalisation OpenMMLab (RGB)
    mean255 = torch.tensor([123.675, 116.28, 103.53], device=x.device).view(1,3,1,1)
    std255  = torch.tensor([58.395,  57.12,  57.375], device=x.device).view(1,3,1,1)
    x_ol = (x01 * 255.0 - mean255) / std255

    # 3) construire les PoseDataSample attendus par predict()
    #    -> on donne la VRAIE box qui a servi au recadrage (bbox_aspect), et le couple center/scale cohérent
    data_samples = []
    K = getattr(model.head, 'num_keypoints', getattr(model.head, 'out_channels', None))
    for i in range(x_ol.shape[0]):
        x1a, y1a, x2a, y2a = map(float, bbox_aspect_np[i])
        cx = 0.5 * (x1a + x2a)
        cy = 0.5 * (y1a + y2a)
        bw = max(1.0, (x2a - x1a))
        bh = max(1.0, (y2a - y1a))

        ds = PoseDataSample()

        # gt_instances : bbox d'origine (côté image), MMPose s’en sert pour la logique interne
        inst = InstanceData()
        inst.bboxes = torch.tensor([[x1a, y1a, x2a, y2a]], dtype=torch.float32, device=device)  # xyxy
        inst.bbox_scores = torch.tensor([1.0], dtype=torch.float32, device=device)
        ds.gt_instances = inst

        # Metainfo : très important pour SimCC decode (style COCO)
        ds.set_metainfo(dict(
            img_shape=(img_h, img_w, 3),           # dimensions de l’entrée RECADRÉE (H,W,C)
            input_size=(img_w, img_h),             # (W,H)
            # center/scale en convention mmpose (pixel_std=200)
            bbox_center=np.array([cx, cy], dtype=np.float32),
            bbox_scale=np.array([bw / 200.0, bh / 200.0], dtype=np.float32),
            input_center=np.array([cx, cy], dtype=np.float32),
            input_scale=np.array([bw / 200.0, bh / 200.0], dtype=np.float32),
            flip_indices=list(range(int(K) if K is not None else 133)),  # pas de TTA flip
            num_keypoints=int(K) if K is not None else 133
        ))
        data_samples.append(ds)

    # 4) predict : RTMPose décode SimCC → (x,y) + scores
    results = model.forward(x_ol, data_samples=data_samples, mode='predict')

    # 5) collect
    kpts_list, scores_list = [], []
    for res in results:
        inst = res.pred_instances
        # keypoints : (K,2) en coords de l'image de référence dans metainfo.
        # Ici on a mis img_shape=(Hcrop,Wcrop) -> donc coords dans le CROP, parfait pour reprojeter via Minv.
        kp = inst.keypoints
        if isinstance(kp, torch.Tensor):
            kp = kp.detach().cpu().numpy()
        sc = getattr(inst, 'scores', None)
        if sc is None:
            sc = getattr(inst, 'keypoint_scores', None)
        if isinstance(sc, torch.Tensor):
            sc = sc.detach().cpu().numpy()
        kpts_list.append(kp.astype(np.float32))
        scores_list.append(sc.astype(np.float32))
    return np.stack(kpts_list, 0), np.stack(scores_list, 0)




def main():
    import argparse
    ap = argparse.ArgumentParser()
    # --- chemin YAML
    ap.add_argument('--config', required=True, help='configs/run_pose_rtmpose_wholebody.yaml')
    # --- overrides éventuels (CLI > YAML)
    ap.add_argument('--cfg', help='override: config MMPose')
    ap.add_argument('--ckpt', help='override: checkpoint RTMPose whole-body')
    ap.add_argument('--pose_inputs_dir', help='override: dossier .npz_float')
    ap.add_argument('--out_dir', help='override: dossier sorties keypoints')
    ap.add_argument('--mode', choices=['train','dev','test'], help='override: un seul mode')
    ap.add_argument('--batch_size', type=int, help='override: batch size')
    ap.add_argument('--device', help='override: cuda:0 | cpu')
    args = ap.parse_args()

    # YAML
    y = OmegaConf.load(args.config)
    cfg = _merge_cli_yaml(args, y)

    # Modèle
    device = torch.device(cfg["model"]["device"])
    model  = load_model(cfg["model"]["cfg_path"], cfg["model"]["ckpt_path"], device=str(device))

    # I/O
    in_root  = Path(cfg["io"]["pose_inputs_dir"])   # /home/nomaco/data/data2/poses/pose_inputs_Phoenix14T
    out_root = Path(cfg["io"]["out_dir"]); out_root.mkdir(parents=True, exist_ok=True)  # /home/nomaco/data/data2/keypoints/rtmpose_wholebody
    modes    = cfg["io"]["modes"]   # ['train','dev','test']

    # Inférence
    bs        = int(cfg["inference"]["batch_size"])
    save_hm   = bool(cfg["inference"]["save_heatmaps"])
    save_sc   = bool(cfg["inference"]["save_scores"])
    hm_act    = str(cfg["inference"]["heatmap_activation"]).lower()

    for mode in modes:
        in_dir  = in_root / mode
        out_dir = out_root / mode
        out_dir.mkdir(parents=True, exist_ok=True)

        npz_paths = sorted(glob.glob(osp.join(str(in_dir), '*.npz')))
        assert npz_paths, f"Aucun .npz dans {in_dir}"

        for npz_path in tqdm.tqdm(npz_paths, desc=f"{mode}", ncols=80):
            base = Path(npz_path).stem   # file_id
            out_path = out_dir / f'{base}_kpts.npz'  # chemin de sortie
            if out_path.exists():
                    continue

            data = np.load(npz_path)

            if 'crops' not in data:
                raise RuntimeError(f"{npz_path} n’est pas en mode npz_float (clé 'crops' absente)")
            crops = data['crops']        # (N,3,H,W) float32 RGB normalisé
            M     = data['M']            # (N,2,3)
            Minv  = data['Minv']         # (N,3,3)
            bbox_aspect = data['bbox_aspect']     # (N,4)
            N, C, H_in, W_in = crops.shape

            kpts_img_all = []
            scores_all   = [] if save_sc else None
            heatmaps_all = [] if save_hm else None

            warned_heatmaps = False

            for sl in batched_idx(N, bs):
                # x = torch.from_numpy(crops[sl]).to(device, non_blocking=True)   # (n, 3, H, W), n ≤ bs
                # hm = forward_heatmaps(model, x)                 # (n,K,hH,hW)

                # # coords via argmax (sur logits — monotone vs sigmoid)
                # n, K, hH, hW = hm.shape
                # coords_hm   = decode_argmax(hm)                 # (n,K,2)
                # coords_crop = hm_to_crop(coords_hm, (W_in, H_in), (hW, hH)).cpu().numpy()   # (n,K,2)

                # # reprojection vers image
                # for i in range(coords_crop.shape[0]):
                #     kpts_img = apply_Minv(coords_crop[i], Minv[sl][i])   # (K,2)
                #     kpts_img_all.append(kpts_img.astype(np.float32))    # liste de (K,2) => (N,K,2)

                # # scores par keypoint
                # if save_sc:
                #     sc = scores_from_heatmaps(hm, hm_act)       # (n,K)
                #     scores_all.append(sc.cpu().numpy().astype(np.float32))  # liste de (n,K)

                # # heatmaps (optionnel et volumineux)
                # if save_hm:
                #     heatmaps_all.append(hm.cpu().numpy())

                # x = torch.from_numpy(crops[sl]).to(device, non_blocking=True)   # (n,3,H,W), RGB in [0, 1]

                kpts_crop, scores_np = run_batch_predict(
                    model,
                    crops[sl],                      # (n,3,H,W) z-score ImageNet
                    bbox_aspect[sl],               # (n,4) x1a,y1a,x2a,y2a (celle de l’affine)
                    img_h=H_in,
                    img_w=W_in,
                    device=str(device)
                )# (n,K,2), (n,K)

                # Reprojection vers l'image d'origine (Minv 3x3 par frame)
                for i in range(kpts_crop.shape[0]):
                    kpts_img = apply_Minv(kpts_crop[i], Minv[sl][i])   # (K,2)
                    kpts_img_all.append(kpts_img.astype(np.float32))

                if save_sc:
                    scores_all.append(scores_np.astype(np.float32))

                if save_hm and not warned_heatmaps:
                    print("[WARN] save_heatmaps=True mais mode='predict' ne renvoie pas de cartes brutes.",
                          "Désactive 'save_heatmaps' ou repasse en mode 'tensor' si tu veux les SimCC/heatmaps.")
                    warned_heatmaps = True



                


                # RGB [0,1] -> RGB [0,255]
                # x255 = x * 255.0  # (n,3,H,W), RGB in [0,255], float32
                
                # OpenMMLab normalization (expects RGB)
                # mean255 = torch.tensor([123.675, 116.28, 103.53], device=x.device).view(1,3,1,1)
                # std255  = torch.tensor([58.395,  57.12,  57.375], device=x.device).view(1,3,1,1)
                # x_norm  = (x255 - mean255) / std255  # (n,3,H,W), RGB normalized

                # Passer en BGR [0..255] (float32)
                # xbgr255 = (x01[:, [2,1,0]] * 255.0)

                # # 3) Normalisation attendue par RTMPose (OpenMMLab 0-255, RGB)
                # mean255 = torch.tensor([123.675, 116.28, 103.53], device=x.device).view(1,3,1,1)
                # std255  = torch.tensor([58.395,  57.12,  57.375], device=x.device).view(1,3,1,1)
                # x = (x255 - mean255) / std255                         # RGB normalisé comme à l’entraînement

                ############################################################
                # if 'probed' not in globals():
                #     print("x stats before model:",
                #         float(x_norm.mean()), float(x_norm.std()), float(x_norm.min()), float(x_norm.max()))
                #     out = forward_tensor(model, x_norm)
                #     if isinstance(out, (list, tuple)) and len(out) == 2 and out[0].dim() == 3:
                #         simcc_x, simcc_y = out
                #         px = simcc_x.softmax(dim=-1).amax(dim=-1)  # (n,K)
                #         py = simcc_y.softmax(dim=-1).amax(dim=-1)
                #         print("px mean/med/max:", float(px.mean()), float(px.median()), float(px.max()))
                #         print("py mean/med/max:", float(py.mean()), float(py.median()), float(py.max()))
                #     else:
                #         hm = out if isinstance(out, torch.Tensor) else out[0]
                #         probs = hm.reshape(hm.size(0), hm.size(1), -1).softmax(dim=-1)
                #         pmax  = probs.max(dim=-1).values
                #         print("pmax mean/med/max:", float(pmax.mean()), float(pmax.median()), float(pmax.max()))
                #     probed = True
                    # break  # décommente pour stopper vite après la sonde
                    # (ne pas oublier d’enlever cette sonde ensuite)

                ############################################################


                # out = forward_tensor(model, xbgr255)

                # Deux cas : SimCC (tuple 3D) ou heatmaps 4D
                # if isinstance(out, (list, tuple)) and len(out) == 2 and out[0].dim() == 3:
                #     # RTMPose (SimCC)
                #     simcc_x, simcc_y = out            # (n,K,Wx), (n,K,Wy)
                #     # print(simcc_x.shape, simcc_y.shape)
                #     coords_crop_t, scores_t = decode_simcc(simcc_x, simcc_y, W_in, H_in)
                # else:
                #     # Heatmaps 2D
                #     hm = out if isinstance(out, torch.Tensor) else out[0]   # (n,K,hH,hW)
                #     coords_crop_t, scores_t = decode_heatmap_argmax(hm, W_in, H_in)

                # coords_crop = coords_crop_t.cpu().numpy()   # (n,K,2)
                # scores_np   = scores_t.cpu().numpy()        # (n,K)

                # # reprojection vers image
                # for i in range(coords_crop.shape[0]):
                #     kpts_img = apply_Minv(coords_crop[i], Minv[sl][i])   # (K,2)
                #     kpts_img_all.append(kpts_img.astype(np.float32))

                # # scores par keypoint
                # if save_sc:
                #     scores_all.append(scores_np.astype(np.float32))

                # # sauvegarde optionnelle des sorties réseau (ATTENTION: SimCC vs heatmaps)
                # if save_hm:
                #     if 'hm' in locals():
                #         # cas heatmaps
                #         heatmaps_all.append(hm.cpu().numpy())                 # (n,K,hH,hW)
                #     else:
                #         # cas SimCC
                #         heatmaps_all.append(dict(
                #             simcc_x=simcc_x.cpu().numpy(),                    # (n,K,Wx)
                #             simcc_y=simcc_y.cpu().numpy()                     # (n,K,Wy)
                #         ))




            kpts_img_all = np.stack(kpts_img_all, axis=0)  # (N,K,2)
            save_kwargs = dict(keypoints=kpts_img_all, M=M, Minv=Minv)

            if save_sc and scores_all:
                sc = np.concatenate(scores_all, axis=0)
                # print("[DBG] scores mean/median/max:", sc.mean(), np.median(sc), sc.max())
                save_kwargs["scores"] = sc  # (N,K)

            np.savez_compressed(out_path, **save_kwargs)

            # kpts_img_all = np.stack(kpts_img_all, axis=0)  # (N,K,2)
            # save_kwargs = dict(keypoints=kpts_img_all, M=M, Minv=Minv)

            # if save_sc and scores_all:
            #     save_kwargs["scores"] = np.concatenate(scores_all, axis=0)  # (N,K)

            # if save_hm and heatmaps_all:
            #     if isinstance(heatmaps_all[0], dict):
            #         # SimCC: concaténer séparément
            #         save_kwargs["simcc_x"] = np.concatenate([d["simcc_x"] for d in heatmaps_all], axis=0)  # (N,K,Wx)
            #         save_kwargs["simcc_y"] = np.concatenate([d["simcc_y"] for d in heatmaps_all], axis=0)  # (N,K,Wy)
            #     else:
            #         # heatmaps 2D
            #         save_kwargs["heatmaps"] = np.concatenate(heatmaps_all, axis=0)  # (N,K,hH,hW)

            # np.savez_compressed(out_path, **save_kwargs)

if __name__ == '__main__':
    main()
