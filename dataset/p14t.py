import torch
from torch.utils.data import Dataset
import os
import numpy as np
from typing import Dict, List, Optional, Union, Any, Tuple
from pathlib import Path
from spamo.constants import *
import random
from typing import Sequence


class Phoenix14T(Dataset):
    """
    Dataset class for the Phoenix14T sign language dataset.
    
    This class handles loading video features and annotations for sign language translation,
    supporting both spatial and spatiotemporal feature types.
    """
    def __init__(
        self,
        anno_root: str,
        vid_root: str,
        feat_root: str,
        mae_feat_root: str,
        poses_feat_root: str,   # AJOUT: répertoire des features de pose (NPZ)
        mode: str = 'dev',
        spatial: bool = False,
        spatiotemporal: bool = False,
        spatial_postfix: str = '',
        spatiotemporal_postfix: Union[str, List[str]] = '',
        poses_feat_postfix: str = '',  # AJOUT: pas utilisé pour l'instant
        # ---- AJOUTS pour les features de pose :
        pose_channels: Sequence[str] = ("xy","v","a"),   # sous-ensembles: "xy","v","a"
        pose_add_conf: bool = True,                      # ajoute conf par joint
        pose_conf_key: str = "confidence",                     # peut être "conf" ou "scores" selon ce que tu as
        pose_valid_key: str = "valid_mask",              # masque bool optionnel
        pose_k: int = 133,                                # nb de joints
        poses_config: bool = False
    ):
        """
        Initialize the Phoenix14T dataset.
        
        Args:
            anno_root: Root directory for annotation files
            vid_root: Root directory for video files
            feat_root: Root directory for spatial features
            mae_feat_root: Root directory for spatiotemporal features
            mode: Dataset split ('train', 'dev', or 'test')
            spatial: Whether to load spatial features
            spatiotemporal: Whether to load spatiotemporal features
            spatial_postfix: Filename postfix for spatial features
            spatiotemporal_postfix: Filename postfix for spatiotemporal features,
                                    can be a string or a list of strings
        """
        super().__init__()
        
        self.anno_root = Path(anno_root)
        self.vid_root = Path(vid_root)
        self.feat_root = Path(feat_root)
        self.mae_feat_root = Path(mae_feat_root)
        self.poses_feat_root = Path(poses_feat_root)   # AJOUT
        self.mode = mode
        self.spatial = spatial
        self.spatiotemporal = spatiotemporal
        self.spatial_postfix = spatial_postfix
        self.poses_config = bool(poses_config)
        if self.poses_config:
            self.spatiotemporal_postfix = poses_feat_postfix  # AJOUT
        else:
            self.spatiotemporal_postfix = spatiotemporal_postfix
        self.pose_channels = tuple(pose_channels)
        self.pose_add_conf = bool(pose_add_conf)
        self.pose_conf_key = pose_conf_key
        self.pose_valid_key = pose_valid_key
        self.pose_k = int(pose_k)

        # Validate inputs
        if not (spatial or spatiotemporal):
            raise ValueError("At least one of 'spatial' or 'spatiotemporal' must be True")
        
        # Load annotations
        anno_path = self.anno_root / f'{mode}_info_ml.npy'
        if not anno_path.exists():
            raise FileNotFoundError(f"Annotation file not found: {anno_path}")
        
        self.data = np.load(anno_path, allow_pickle=True).item()
        
        # Set up directory paths
        self.spatial_dir = self.feat_root / self.mode
        if not self.poses_config:
            self.spatiotemporal_dir = self.mae_feat_root / self.mode
        else:
            self.spatiotemporal_dir = self.poses_feat_root / self.mode
        
        # Validate that key directories exist
        self._validate_directories()

    def _pack_pose_npz_to_tensor(self, npz_path: Path) -> torch.Tensor:
        """
        Lit FILEID_feat.npz et fabrique un Tensor [T, D] en concaténant
        les canaux demandés frame-par-frame (ordre : xy | v | a | [conf]).
        """
        Z = np.load(npz_path, allow_pickle=True)
        K = self.pose_k

        xs = []
        T = None

        def _flat(arr2):
            # arr2: [T,K,2] -> [T, 2K]
            return arr2.reshape(arr2.shape[0], -1)

        if "xy" in self.pose_channels:
            kp = Z["keypoints_norm"].astype(np.float32)   # (T,K,2)
            T = kp.shape[0] if T is None else T
            xs.append(_flat(kp))

        if "v" in self.pose_channels:
            vel = Z["vel_norm"].astype(np.float32)        # (T,K,2)
            xs.append(_flat(vel))

        if "a" in self.pose_channels:
            acc = Z["acc_norm"].astype(np.float32)        # (T,K,2)
            xs.append(_flat(acc))

        if self.pose_add_conf:
            # clé "conf" (lissée) si dispo, sinon "scores"
            if self.pose_conf_key in Z.files:
                conf = Z[self.pose_conf_key].astype(np.float32)   # (T,K)
            elif "scores" in Z.files:
                conf = Z["scores"].astype(np.float32)
            else:
                # pas de conf dispo -> colonne de 1.0
                conf = np.ones((T, K), dtype=np.float32)
            xs.append(conf)  # (T,K)

            # confiance par frame (moyenne sur les K joints)
            if self.pose_conf_key in Z.files:
                frame_conf = Z[self.pose_conf_key].astype(np.float32).mean(axis=1)  # [T]
            elif "scores" in Z.files:
                frame_conf = Z["scores"].astype(np.float32).mean(axis=1)
            else:
                frame_conf = np.ones((T,), dtype=np.float32)
        else:
            frame_conf = np.ones((T,), dtype=np.float32)

        assert len(xs) > 0, "Aucun canal sélectionné pour les features de pose."
        X = np.concatenate(xs, axis=1).astype(np.float32)  # [T, D]
        return torch.from_numpy(X), torch.from_numpy(frame_conf)  # <--- renvoyer aussi [T]

    def _validate_directories(self) -> None:
        """Validate that all necessary directories exist."""
        if self.spatial and not self.spatial_dir.exists():
            raise FileNotFoundError(f"Spatial feature directory not found: {self.spatial_dir}")
        
        if self.spatiotemporal and not self.spatiotemporal_dir.exists():
            raise FileNotFoundError(f"Spatiotemporal feature directory not found: {self.spatiotemporal_dir}")

    def _load_spatial_features(self, file_id: str) -> torch.Tensor:
        """
        Load spatial features for a given file ID.
        
        Args:
            file_id: The file identifier
            
        Returns:
            Tensor containing spatial features
            
        Raises:
            FileNotFoundError: If the feature file doesn't exist
        """
        feat_path = self.spatial_dir / f"{file_id}{self.spatial_postfix}.npy"
        if not feat_path.exists():
            raise FileNotFoundError(f"Spatial feature file not found: {feat_path}")
        
        return torch.tensor(np.load(feat_path))

    def _load_spatiotemporal_features(self, file_id: str) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        Load spatiotemporal features for a given file ID.
        
        Args:
            file_id: The file identifier
            
        Returns:
            Tensor or list of tensors containing spatiotemporal features
            
        Raises:
            FileNotFoundError: If any feature file doesn't exist
        """
        if isinstance(self.spatiotemporal_postfix, str):
            glor_path = self.spatiotemporal_dir / f"{file_id}{self.spatiotemporal_postfix}.npy"
            if not glor_path.exists():
                raise FileNotFoundError(f"Spatiotemporal feature file not found: {glor_path}")
            return torch.tensor(np.load(glor_path))
        else:
            # Handle multiple spatiotemporal features
            features = []
            for postfix in self.spatiotemporal_postfix:
                path = self.spatiotemporal_dir / f"{file_id}{postfix}.npy"
                if not path.exists():
                    raise FileNotFoundError(f"Spatiotemporal feature file not found: {path}")
                features.append(torch.tensor(np.load(path)))
            return features
        
    def _load_poses_features(
        self, file_id: str
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        List[Tuple[torch.Tensor, Optional[torch.Tensor]]]
    ]:
        """
        Si le chemin pointe vers un .npz (poses), lit via _pack_pose_npz_to_tensor et renvoie (feats[T,D], frame_conf[T]).
        Sinon, fallback .npy (VideoMAE) et renvoie (feats[T,1024], ones[T]).
        Si spatiotemporal_postfix est une liste, renvoie une liste de tuples.
        """
        def _load_one(postfix: str):
            path = self.spatiotemporal_dir / f"{file_id}{postfix}"
            npz = path.with_suffix(".npz")
            npy = path.with_suffix(".npy")

            if npz.exists():
                # → (tensor[T,D], conf[T])
                return self._pack_pose_npz_to_tensor(npz)
            elif npy.exists():
                # legacy VideoMAE: [clips, 1024]
                feats = torch.tensor(np.load(npy))
                T = feats.shape[0]
                conf = torch.ones(T, dtype=feats.dtype)
                return feats, conf
            else:
                raise FileNotFoundError(f"Spatiotemporal feature file not found: {npz} or {npy}")

        if isinstance(self.spatiotemporal_postfix, str):
            return _load_one(self.spatiotemporal_postfix)
        else:
            # rare: plusieurs flux → liste de tuples
            out: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
            for postfix in self.spatiotemporal_postfix:
                out.append(_load_one(postfix))
            return out

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a dataset item by index.
        
        Args:
            index: The index of the item to retrieve
            
        Returns:
            Dictionary containing all features and metadata for the item
        """
        data = self.data[index]
        file_id = data['fileid']
        pixel_value = None
        glor_value = None
        
        # Ajoute ce print pour logguer l'index et le file_id
        # print(f"[DEBUG] Loading index: {index}, file_id: {file_id}", flush=True)

        # Load spatial features if enabled
        if self.spatial:
            try:
                pixel_value = self._load_spatial_features(file_id)
                # print(f"[DEBUG] pixel_value loaded for index: {index}, shape: {pixel_value.shape}", flush=True)
                # if torch.isnan(pixel_value).any() or torch.isinf(pixel_value).any():
                #     print(f"[WARNING] NaN or inf in pixel_value for {file_id}", flush=True)
            except FileNotFoundError as e:
                print(f"Warning: {e}. Returning empty tensor.")
                pixel_value = torch.tensor([])
        
        # Load spatiotemporal features if enabled
        glor_conf = None
        if self.spatiotemporal:
            try:
                if self.poses_config:
                    glor_value, glor_conf = self._load_poses_features(file_id)
                else:
                    glor_value = self._load_spatiotemporal_features(file_id)
                # if isinstance(glor_value, list):
                #     for i, g in enumerate(glor_value):
                #         print(f"[DEBUG] glor_value[{i}] loaded for index: {index}, shape: {g.shape}", flush=True)
                #         if torch.isnan(g).any() or torch.isinf(g).any():
                #             print(f"[WARNING] NaN or inf in glor_value[{i}] for {file_id}", flush=True)
                # else:
                #     print(f"[DEBUG] glor_value loaded for index: {index}, shape: {glor_value.shape}", flush=True)
                #     if torch.isnan(glor_value).any() or torch.isinf(glor_value).any():
                #         print(f"[WARNING] NaN or inf in glor_value for {file_id}", flush=True)
            except FileNotFoundError as e:
                print(f"Warning: {e}. Returning empty tensor.")
                if isinstance(self.spatiotemporal_postfix, str):
                    glor_value = torch.tensor([])
                else:
                    glor_value = [torch.tensor([])]
        
        # Create result dictionary with normalized text
        result = {
            'pixel_value': pixel_value,
            'glor_value': glor_value,
            'glor_conf': glor_conf if self.poses_config else None,
            'bool_mask_pos': None,
            'text': self._normalize_text(data['text']),
            'gloss': data['gloss'],
            'id': file_id,
            'num_frames': len(pixel_value) if pixel_value is not None else 0,
            'vid_path': str(self.vid_root / 'features' / 'fullFrame-256x256px' / data['folder']),
            'lang': 'German'
        }
        
        # Add language texts if available
        for lang in ['en', 'es', 'fr']:
            if f'{lang}_text' in data:
                result[f'{lang}_text'] = data[f'{lang}_text']
        
        # Store original data for reference
        result['original_info'] = data
        
        return result

    def _normalize_text(self, text: str) -> str:
        """
        Normalize text by ensuring it ends with a period.
        
        Args:
            text: Input text to normalize
            
        Returns:
            Normalized text
        """
        text = text.strip()
        if not text.endswith('.'):
            text = f"{text}."
        return text

    def __len__(self) -> int:
        """Get the number of items in the dataset."""
        return len(self.data) - 1

    @staticmethod
    def collate_fn(batch: List[Dict]) -> List[Dict]:
        return batch





