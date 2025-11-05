import os
import torch
import torch.nn as nn
import random
import math
from typing import Dict, List, Optional, Tuple, Any, Union, cast

import torch.nn.functional as F

from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, T5ForConditionalGeneration
from transformers import BertConfig, BertModel
from peft.peft_model import PeftModel
from peft import LoraConfig # type: ignore[reportAttributeAccessIssue]
from peft.mapping import get_peft_model
from peft.utils.peft_types import TaskType

from spamo.tconv import TemporalConv
from utils.helpers import create_mask, derangement
from spamo.mm_projector import build_vision_projector
from utils.evaluate import evaluate_results
from spamo.clip_loss import clip_loss
from spamo.asb import AbstractSLT
from transformers import get_cosine_schedule_with_warmup, PreTrainedModel


os.environ["TOKENIZERS_PARALLELISM"] = "false"


torch.set_float32_matmul_precision('high')


class FlanT5SLT(AbstractSLT):
    """
    FlanT5-based Sign Language Translation model with multimodal capabilities.
    """
    def __init__(
        self, 
        tuning_type: str = 'lora', 
        model_name: Optional[str] = None, 
        frame_sample_rate: int = 1, 
        prompt: str = '',
        input_size: int = 1024,
        spatiotemp_in: int = 1024,     # <-- AJOUT: dimension d'entrée du flux spatio-temporel
        poses_config: bool = False, # <-- AJOUT: si True, spatiotemp_in correspond aux features de pose
        fusion_mode: str = 'joint',
        inter_hidden: int = 768,
        max_frame_len: int = 1024,
        max_txt_len: int = 64,
        cross_modal_align: bool = False,
        warm_up_steps: Optional[int] = None,
        combined_loss: bool = False,
        alpha: float = 0.1,
        use_resampler: bool = False,
        sampling_length: int = 64,
        cache_dir: str = "/data3/models",
        use_in_context: bool = False,
        num_in_context: int = 0,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        # Configuration parameters
        self.input_size = input_size
        self.spatiotemp_in = spatiotemp_in
        self.poses_config = poses_config
        self.prompt = prompt
        self.model_name = model_name
        self.frame_sample_rate = frame_sample_rate
        self.fusion_mode = fusion_mode
        self.inter_hidden = inter_hidden
        self.max_frame_len = max_frame_len
        self.max_txt_len = max_txt_len
        self.tuning_type = tuning_type
        self.cross_modal_align = cross_modal_align
        self.warm_up_steps = warm_up_steps
        self.combined_loss = combined_loss
        self.alpha = alpha
        self.use_resampler = use_resampler
        self.sampling_length = sampling_length
        self.cache_dir = cache_dir
        self.use_in_context = use_in_context
        self.num_in_context = num_in_context
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        
        if model_name is None:
            raise ValueError("model_name must be a string, not None")
        self.prepare_models()

        # Apply the selected tuning strategy
        if tuning_type == 'freeze':
            self._freeze_model()
        elif tuning_type == 'lora':
            self._apply_lora()

        self.set_container()
        
    # def load_pretrained_weights(self, checkpoint_path: str) -> None:
    #     """Load weights from a pretrained checkpoint."""
    #     checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        
    #     # Get model's state dict
    #     model_state_dict = self.state_dict()
    #     checkpoint_state_dict = checkpoint['state_dict']
        
    #     # Filter out mismatched keys
    #     filtered_state_dict = {}
    #     for k, v in checkpoint_state_dict.items():
    #         if k in model_state_dict and v.size() == model_state_dict[k].size():
    #             filtered_state_dict[k] = v
        
    #     # Load the filtered state dict
    #     self.load_state_dict(filtered_state_dict)
    #     print(f'Checkpoint loaded from {checkpoint_path}. Loaded {len(filtered_state_dict)}/{len(checkpoint_state_dict)} parameters.')
    
    def load_pretrained_weights(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.load_state_dict(checkpoint['state_dict'])
        print(f'Checkpoint is loaded from {checkpoint_path}.')

    def _apply_lora(self) -> None:
        """Apply LoRA adapter to the T5 model."""
        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=["q", "v"],
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type=TaskType.SEQ_2_SEQ_LM
        )
        # self.t5_model = get_peft_model(self.t5_model, lora_config)
        peft_model = get_peft_model(cast(PreTrainedModel, self.t5_model), lora_config)
        if isinstance(peft_model, tuple):
            self.t5_model = peft_model[0]
        else:
            self.t5_model = peft_model
        print("LoRA adapter applied to T5 model.")

    def _freeze_model(self) -> None:
        """Freeze the T5 model parameters."""
        model = self.t5_model[0] if isinstance(self.t5_model, tuple) else self.t5_model
        # self.t5_model.eval()
        model.eval()
        for params in model.parameters():
            params.requires_grad = False
        print("T5 model frozen.")

    def set_container(self) -> None:
        self.generated = []
        self.references = []

    def prepare_models(self) -> None:
        """
        Prepare the textual and visual models.
        This method initializes the T5 model, tokenizer, and vision projectors.
        """
        t5_model = self.model_name
        
        # Load the textual model
        self.t5_model = T5ForConditionalGeneration.from_pretrained(
            t5_model, 
            cache_dir=self.cache_dir,
            torch_dtype=torch.bfloat16, 
        )
        
        # Load the tokenizer
        self.t5_tokenizer = AutoTokenizer.from_pretrained(
            t5_model, 
            cache_dir=self.cache_dir,
            max_length=self.max_txt_len,
        )

        # Load the vision projectors
        self.spatio_proj = nn.Sequential(
            build_vision_projector('linear', self.input_size, self.inter_hidden),
            nn.LayerNorm(self.inter_hidden)
        )
        if not self.poses_config:
            self.spatiotemp_proj = nn.Sequential(
                build_vision_projector('linear', 1024, self.inter_hidden),
                nn.LayerNorm(self.inter_hidden)
            )
        else:
            self.spatiotemp_proj = nn.Sequential(
                build_vision_projector('linear', self.spatiotemp_in, self.inter_hidden),  # au lieu de 1024/931
                nn.LayerNorm(self.inter_hidden)
            )
        # Les premières projections (spatio_proj, spatiotemp_proj) servent à harmoniser les features visuelles entre elles.
        if isinstance(self.t5_model, tuple): # Check if the model is a tuple (e.g., from PEFT)
            model = self.t5_model[0]
        else:
            model = self.t5_model
        self.fusion_proj = build_vision_projector('mlp2x_gelu', self.inter_hidden, model.config.hidden_size)
        # La dernière projection (fusion_proj) sert à harmoniser les features visuelles avec le modèle T5 (et à enrichir la fusion).
        
        # Load the temporal encoder
        self.temporal_encoder = TemporalConv(self.inter_hidden, self.inter_hidden)

        # if self.cross_modal_align:
        self.logit_scale = nn.Parameter(torch.tensor(2.6592))

    def prepare_inputs(
        self, 
        visual_outputs: torch.Tensor, 
        visual_mask: torch.Tensor, 
        samples: Dict, 
        split: str, 
        batch_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor]:
        """
        Prepare combined inputs for the T5 model.
        
        Args:
            visual_outputs: Visual features
            visual_mask: Mask for visual features
            samples: Input samples
            split: Current split (train, val, test)
            batch_idx: Current batch index
            
        Returns:
            Tuple of (joint_outputs, joint_mask, output_tokens, targets)
        """
        bs = visual_outputs.shape[0]
        
        # Prepare the prompt with language information
        prompts = [f'{self.prompt}'] * bs
        prompts = [p.format(l) for p, l in zip(prompts, samples['lang'])]
        # Exemple : ["traduire en français :", "traduire en anglais :", ...]
        
        if self.use_in_context:
            prompts = [f"{p} {c}" for p, c in zip(prompts, samples['ex_lang_trans'])]
            # Ajoute du contexte (exemples de traduction) au prompt si use_in_context est activé
            # Shape : [batch_size]
            # Exemple : ["traduire en français : en=hello=bonjour", ...]
        
        # Tokenize prompts
        input_tokens = self.t5_tokenizer(
            prompts,             # ex : ["traduire en français :", "traduire en anglais :"]
            padding="longest",   # Ajoute du padding à droite pour que toutes les séquences aient la même longueur (celle du prompt le plus long du batch).
            truncation=True,     # Coupe les prompts trop longs (si besoin).
            return_tensors="pt", # Retourne les résultats sous forme de tensors PyTorch.
        ).to(self.device)
        # input_tokens.input_ids : 2D Tensor [batch_size, max_prompt_len]
            # Par exp : [[  71,  345,   12,    3,    1,    1],
            #            [  71,  456,   12,    3,    7,    1]]   1 ID du Token => PAD

        # input_tokens.attention_mask : 2D Tensor
            # Shape : [batch_size, max_prompt_len]
            # Contenu : 1 pour chaque token réel, 0 pour le padding.


        # Get lengths for visual and prompt sequences
        visual_lengths = visual_mask.sum(1) # [batch_size]
        prompt_lengths = input_tokens.attention_mask.sum(1) # [batch_size]
        new_lengths = visual_lengths + prompt_lengths # [batch_size]
        
        # Convert tokens to embeddings
        input_embeds = self.t5_model.encoder.embed_tokens(input_tokens.input_ids) # type: ignore
        # input_embeds : [batch_size, max_prompt_len, t5_hidden_size]
        # Embeddings des tokens du prompt (même dimension que les features visuelles projetées)

        # Concatenate visual and text embeddings
        joint_outputs = []
        for i in range(bs):
            vis_out = visual_outputs[i, :visual_lengths[i], :]
            prompt_embeds = input_embeds[i, :prompt_lengths[i], :]
            concat_sample = torch.cat((vis_out, prompt_embeds), dim=0)
            joint_outputs.append(concat_sample) # joint_outputs : liste de Tensors 2D : [[real num_features_i + prompt_seq_len_i, t5_hidden_size]]
        
        # Pad the combined embeddings
        joint_outputs = pad_sequence(joint_outputs, batch_first=True)   # Tensor 3D : [batch_size, max_seq_len, t5_hidden_size]
        joint_mask = create_mask(seq_lengths=new_lengths.tolist(), device=str(self.device))  # [batch_size, max_seq_len]
        
        # Tokenize target texts
        output_tokens = self.t5_tokenizer(
            samples['text'],
            padding="longest",
            return_tensors="pt",
        ).to(self.device)   
        # output_tokens.input_ids : [batch_size, max_txt_len]
        # output_tokens.attention_mask : [batch_size, max_txt_len]
        
        # Prepare target labels (replace pad tokens with -100)
        targets = output_tokens.input_ids.masked_fill(
            output_tokens.input_ids == self.t5_tokenizer.pad_token_id, -100
        ) 
        # -100 is used to ignore padding tokens in the loss calculation  
        # targets : [batch_size, max_txt_len] avec -100 pour les tokens de padding
        # Exp : targets =
        # [[  71,  345,   12,    3, -100, -100],
        # [  71,  456,   12,    3,    7, -100]]
        
        return joint_outputs, joint_mask, output_tokens, targets

    def prepare_visual_inputs(self, samples: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare visual inputs based on the fusion mode.
        
        Args:
            samples: Input samples containing visual features
            
        Returns:
            Tuple of (visual_outputs, visual_masks)
        """

        spatial_outputs = None
        spatial_mask = None
        spatiotemporal_outputs = None
        spatiotemporal_mask = None

        # Determine which visual features to use based on fusion mode
        if self.fusion_mode in ['joint']:
            spatial = spatiotemporal = True
        else:
            spatial = self.fusion_mode == 'spatial'
            spatiotemporal = self.fusion_mode == 'spatiotemporal'

        # Process spatial features if needed
        if spatial:
            pixel_values = pad_sequence(samples['pixel_values'], batch_first=True).to(self.device) # assemble la liste de Tensors (de longueur variable) en un Tensor 3D
            # Entrée : liste de Tensors : [[num_frames_i, feature_dim]]
            # Sortie : Tensor 3D : [batch_size, max_num_frames, feature_dim]
            spatial_outputs = self.spatio_proj(pixel_values) # applique MLP pour adapter la dimension des features à celle attendue par le modèle T5
            # Sortie : [batch_size, max_num_frames, hidden_layers (feature_dim adaptée à T5)]
            spatial_mask = create_mask(seq_lengths=samples['num_frames'], device=str(self.device)) # masque de la longueur des séquences spatiales, pour chaque échantillon du batch, pour ignorer les frames padding
            # [batch_size, max_num_frames] spatial_mask =
                                            # [[1, 1, 1, 0, 0],   # 3 frames valides, 2 padding
                                            #  [1, 1, 1, 1, 1],   # 5 frames valides, 0 padding
                                            #  [1, 1, 0, 0, 0]]   # 2 frames valides, 3 padding

        # ----- Spatio-temporal (VideoMAE ou Poses) -----
        joint_conf = None  # on va le renseigner plus bas

        # Process spatiotemporal features if needed
        if spatiotemporal and len(samples['glor_values']) > 0:
            # spatiotemporal_outputs = pad_sequence(samples['glor_values'], batch_first=True)
            # # Entrée : liste de tensors [glor_len_i, feature_dim]
            # # Sortie : tensor [batch_size, max_glor_len, feature_dim]
            # spatiotemporal_outputs = self.spatiotemp_proj(spatiotemporal_outputs)
            # # Passage dans le projecteur pour adapter la dimension
            # # Sortie : [batch_size, max_glor_len, hidden_layers (feature_dim adaptée à T5)]
            # spatiotemporal_mask = create_mask(seq_lengths=samples['glor_lengths'], device=str(self.device))
            # # Création du masque pour indiquer quelles positions sont valides (1) ou padding (0)

            # # Confiance par frame (si fournie par le Dataset/get_inputs)
            # if 'glor_conf' in samples and len(samples['glor_conf']) == len(samples['glor_values']):
            #     conf_pad = pad_sequence(samples['glor_conf'], batch_first=True)  # [B, Tst_max]
            #     conf_pad = conf_pad.clamp_(0, 1)
            #     spatiotemporal_outputs = spatiotemporal_outputs * conf_pad.unsqueeze(-1)   # <-- pondération appliquée ici
            # else:
            #     conf_pad = None
            # 1) on pad la liste des tenseurs [Ti, Dst] en un seul tensor [B, Tst_max, Dst]
            st = pad_sequence(samples['glor_values'], batch_first=True).to(self.device)   # [B, Tst_max, Dst]

            # 2) si on a aussi la liste des confiances [Ti], on la pad -> [B, Tst_max] et on sécurise
            if 'glor_conf' in samples and len(samples['glor_conf']) == len(samples['glor_values']):
                conf_pad = pad_sequence(samples['glor_conf'], batch_first=True).to(self.device)  # [B, Tst_max]
                conf_pad = conf_pad.clamp_(0, 1)

                # 3) pondération frame-wise : on multiplie chaque vecteur par la confiance de sa frame
                # st = st * conf_pad.unsqueeze(-1)   # broadcasting sur la dimension feature
            else:
                conf_pad = None
            
            # 2) Mask plein à la cadence d’origine
            glor_mask_full = create_mask(seq_lengths=samples['glor_lengths'], device=str(self.device))  # [B, Tst_max]

            # 3) Downsampling temporel (moyenne sur fenêtres)
            POOL_K = 20        # essaie 8 puis 16 puis 20
            POOL_STRIDE = 20  # essaie 8 puis 16 puis 20

            # Features -> [B, T_ds, Dst]
            st_ds = F.avg_pool1d(
                st.transpose(1, 2), kernel_size=POOL_K, stride=POOL_STRIDE, ceil_mode=True
            ).transpose(1, 2)

            # Mask -> [B, T_ds] (True si au moins 1 frame valide dans la fenêtre)
            mask_ds = F.max_pool1d(
                glor_mask_full.unsqueeze(1).float(),
                kernel_size=POOL_K, stride=POOL_STRIDE, ceil_mode=True
            ).squeeze(1).to(torch.bool)

            # Confiances -> [B, T_ds] (moyenne de la fenêtre)
            conf_ds = None
            if conf_pad is not None:
                conf_ds = F.avg_pool1d(
                    conf_pad.unsqueeze(1),
                    kernel_size=POOL_K, stride=POOL_STRIDE, ceil_mode=True
                ).squeeze(1)

            # 4) Projection + sortie (on remplace les variables d’origine)
            spatiotemporal_outputs = self.spatiotemp_proj(st_ds)  # [B, T_ds, inter_hidden]
            spatiotemporal_mask = mask_ds
            conf_pad = conf_ds  # [B, T_ds] ou None

            # 4) puis on projette dans l’espace commun (mêmes dimensions que l’autre flux)
            # spatiotemporal_outputs = self.spatiotemp_proj(st)  # [B, Tst_max, inter_hidden]

            # 5) masque binaire (longueurs réelles) pour le padding
            # spatiotemporal_mask = create_mask(seq_lengths=samples['glor_lengths'], device=str(self.device))
        else:
            conf_pad = None
        
        # # ===== INSERT HERE: pools par flux pour la perte contrastive séparée =====
        # def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        #     m = mask.to(x.dtype).unsqueeze(-1)            # [B,T,1]
        #     return (x * m).sum(1) / m.sum(1).clamp(min=1e-6)

        # se_pool = None
        # pose_pool = None

        # if spatial:
        #     # spatial_outputs: [B, Ts, inter_hidden], spatial_mask: [B, Ts] (bool)
        #     se_pool = _masked_mean(spatial_outputs, spatial_mask)                    # [B, inter_hidden]
        # if spatiotemporal:
        #     # spatiotemporal_outputs: [B, Tp, inter_hidden], spatiotemporal_mask: [B, Tp] (bool)
        #     m = spatiotemporal_mask.to(spatiotemporal_outputs.dtype)                 # [B, Tp]
        #     # if conf_pad is not None:
        #     #     m = m * conf_pad                                                     # pondération optionnelle par conf moyenne de fenêtre
        #     pose_pool = (spatiotemporal_outputs * m.unsqueeze(-1)).sum(1) / m.unsqueeze(-1).sum(1).clamp(min=1e-6)

        # # projette vers le hidden T5 en réutilisant fusion_proj (opère sur la dernière dim)
        # samples['_se_pool']   = None if se_pool  is None else self.fusion_proj(se_pool.unsqueeze(1)).squeeze(1)     # [B, t5_hidden]
        # samples['_pose_pool'] = None if pose_pool is None else self.fusion_proj(pose_pool.unsqueeze(1)).squeeze(1)  # [B, t5_hidden]
        # # ===== FIN INSERT =====
        
        # Combine features for joint mode
        if self.fusion_mode == 'joint':
            # Ensure both spatial and spatiotemporal features are available
            assert spatial_outputs is not None
            assert spatial_mask is not None
            assert spatiotemporal_outputs is not None
            assert spatiotemporal_mask is not None

            bs = spatial_outputs.shape[0] # batch size
            spatial_length = spatial_mask.sum(1) # length (real frames_num) of each sample in the batch
            spatiotemporal_length = spatiotemporal_mask.sum(1) # length (real glor_len) of each sample in the batch
            new_length = spatial_length + spatiotemporal_length # new length for each sample after concatenation : Tensor [batch_size]
            
            # Concatenate spatial and spatiotemporal features for each sample
            joint_outputs = []
            for i in range(bs):
                valid_spatial_output = spatial_outputs[i, :spatial_length[i], :] # [real num_features, feature_dim (adaptée à T5)] 
                valid_spatiotemporal_output = spatiotemporal_outputs[i, :spatiotemporal_length[i], :] # [real glor_len, feature_dim (adaptée à T5)]
                concat_sample = torch.cat((valid_spatial_output, valid_spatiotemporal_output), dim=0) # [real num_features + glor_len, feature_dim (adaptée à T5)]
                joint_outputs.append(concat_sample) # Au final => liste de Tensors 2D : [[real num_features_i + real glor_len_i, feature_dim (adaptée à T5)]]
            joint_outputs = pad_sequence(joint_outputs, batch_first=True) # Tensor 3D : [batch_size, max_seq_len, feature_dim (adaptée à T5)]
            
            # Confiance conjointe si on a conf_pad
            if conf_pad is not None:
                Lmax = joint_outputs.shape[1]
                joint_conf = torch.ones((bs, Lmax),
                                        dtype=spatiotemporal_outputs.dtype,
                                        device=spatiotemporal_outputs.device)
                for i in range(bs):
                    ls = int(spatial_length[i].item())
                    lg = int(spatiotemporal_length[i].item())
                    joint_conf[i, ls:ls+lg] = conf_pad[i, :lg]
                samples['joint_conf'] = joint_conf  # pour un usage ultérieur (loss/masquage doux)
            else:
                samples['joint_conf'] = None

            # Apply temporal encoder
            visual_conv_outputs = self.temporal_encoder(    # applique le module de convolution temporelle (CNN 1D) : return dict{visual_feat, feat_len}
                joint_outputs.permute(0,2,1), torch.tensor(new_length.tolist(), device=self.device)
            )   # permutation obligatoire pour que le module CNN 1D fonctionne : [batch_size, feature_dim (adaptée à T5), max_seq_len]
                # comme ca chaque vecteur_i contient la valeur du feature_j dans les num_frames_i frames du sample_i (Capturer la transition temporel de chaque feature !)
                # Sans cette permutation, la convolution traiterait les features comme la séquence temporelle, ce qui n’a pas de sens ici.

            visual_outputs = visual_conv_outputs['visual_feat'].permute(1,0,2) # [batch_size, seq_len_out, feature_dim] avec padding
            visual_masks = create_mask(
                seq_lengths=visual_conv_outputs['feat_len'].to(torch.int).tolist(), 
                device=str(self.device)
            ) # [batch_size, seq_len_out] avec 1 pour les frames valides et 0 pour le padding
        else:
            # Use single feature type
            if spatial:
                assert spatial_outputs is not None # Ensure both spatial and spatiotemporal features are available
                spatial_conv_outputs = self.temporal_encoder(
                    spatial_outputs.permute(0,2,1), torch.tensor(samples['num_frames'], device=self.device)
                )
                visual_outputs = spatial_conv_outputs['visual_feat'].permute(1,0,2)
                visual_masks = create_mask(
                    seq_lengths=spatial_conv_outputs['feat_len'].to(torch.int).tolist(), 
                    device=str(self.device)
                )
                samples['joint_conf'] = None  # pas de conf conjointe ici

            elif spatiotemporal:
                visual_outputs = spatiotemporal_outputs
                visual_masks = spatiotemporal_mask
                samples['joint_conf'] = conf_pad  # peut être None (VideoMAE) ou [B, Tst_max] (poses)
            else:
                raise NotImplementedError("Invalid fusion mode")
        
        assert visual_outputs is not None, "visual_outputs is None!"
        assert visual_masks is not None, "visual_masks is None!"
        return visual_outputs, visual_masks

    def get_inputs(self, batch: List) -> Dict:
        """
        Agrège le batch en listes de tenseurs (longueurs variables), et
        remonte aussi la confiance par frame si fournie par le Dataset.
        Compatible VideoMAE (poses_config=False) et Poses (poses_config=True).
        """
        pixel_values, glor_values, masks, ids = [], [], [], []
        texts, glosses = [], []
        num_frames, glor_lengths, langs = [], [], []
        ex_lang_translations = []
        glor_confs = []  # confiance par frame (liste de Tensors[T])

        max_frame_len = self.max_frame_len

        for sample in batch:
            # if sample['pixel_value'].shape[0] == 0:
            #     # on ignore les samples vides côté spatial
            #     continue

            # # Sous-échantillonnage spatial
            # nframe = math.ceil(sample['num_frames'] / self.frame_sample_rate)
            # pval = sample['pixel_value'][::self.frame_sample_rate]

            # # Crop si trop long
            # if nframe > max_frame_len:
            #     nframe = max_frame_len
            #     start_index = random.randint(0, pval.size(0) - max_frame_len)
            #     pval = pval[start_index:start_index + max_frame_len]

            # # Métadonnées
            # ids.append(sample['id'])
            # texts.append(sample['text'].lower())
            # glosses.append(sample['gloss'])
            # langs.append(sample['lang'])

            # _ex_lang_trans = [
            #     f"{sample.get('en_text','')}={sample['text']}",
            #     f"{sample.get('fr_text','')}={sample['text']}",
            #     f"{sample.get('es_text','')}={sample['text']}"
            # ]
            # _ex_lang_trans = _ex_lang_trans[:self.num_in_context]
            # ex_lang_translations.append(' '.join(_ex_lang_trans))

            # # Push spatial
            # num_frames.append(nframe)
            # pixel_values.append(pval)

            #################################   HERE    #################################
            has_spatial = sample['pixel_value'] is not None and sample['pixel_value'].numel() > 0

            # ===== Métadonnées (toujours) =====
            ids.append(sample['id'])
            texts.append(sample['text'].lower())
            glosses.append(sample['gloss'])
            langs.append(sample['lang'])

            _ex_lang_trans = [
                f"{sample.get('en_text','')}={sample['text']}",
                f"{sample.get('fr_text','')}={sample['text']}",
                f"{sample.get('es_text','')}={sample['text']}"
            ]
            _ex_lang_trans = _ex_lang_trans[:self.num_in_context]
            ex_lang_translations.append(' '.join(_ex_lang_trans))

            # ===== Spatial (optionnel) =====
            if has_spatial:
                nframe = math.ceil(sample['num_frames'] / self.frame_sample_rate)
                pval = sample['pixel_value'][::self.frame_sample_rate]
                if nframe > max_frame_len:
                    nframe = max_frame_len
                    start_index = random.randint(0, pval.size(0) - max_frame_len)
                    pval = pval[start_index:start_index + max_frame_len]
                num_frames.append(nframe)
                pixel_values.append(pval)
            else:
                # garder les listes alignées, même si on n’utilise pas le flux spatial
                num_frames.append(0)
                pixel_values.append(torch.empty(0, self.input_size, dtype=torch.float32))
            #################################   HERE    #################################

            # Spatio-temp (VideoMAE ou Poses) — facultatif
            if sample.get('glor_value', None) is not None:
                if isinstance(sample['glor_value'], list):
                    # rare: multi-flux → concat sur T
                    feats_cat = torch.cat(sample['glor_value'], dim=0)
                    glor_values.append(feats_cat)
                    glor_lengths.append(len(feats_cat))

                    if 'glor_conf' in sample and isinstance(sample['glor_conf'], list) and len(sample['glor_conf']) > 0:
                        conf_cat = torch.cat(sample['glor_conf'], dim=0)
                        glor_confs.append(conf_cat)
                    else:
                        glor_confs.append(torch.ones(glor_lengths[-1], dtype=feats_cat.dtype))
                else:
                    feats = sample['glor_value']
                    glor_values.append(feats)
                    glor_lengths.append(len(feats))

                    conf = sample.get('glor_conf', None)
                    if isinstance(conf, torch.Tensor) and conf.numel() > 0:
                        glor_confs.append(conf)
                    else:
                        glor_confs.append(torch.ones(glor_lengths[-1], dtype=feats.dtype))

        # derangement des prompts d’exemples
        ex_lang_translations = derangement(ex_lang_translations)

        return {
            'pixel_values': pixel_values,     # List[Tensor[T_i, Dspatial]]
            'glor_values':  glor_values,      # List[Tensor[T_i, Dst]] (VideoMAE ou Poses)
            'glor_conf':    glor_confs,       # List[Tensor[T_i]] (si non dispo: des 1.0)
            'bool_mask_pos': masks,
            'ids': ids,
            'text': texts,
            'ex_lang_trans': ex_lang_translations,
            'gloss': glosses,
            'lang': langs,
            'num_frames': num_frames,
            'glor_lengths': glor_lengths,
        }



    # def get_inputs(self, batch: List) -> Dict:
    #     """
    #     Process batch inputs into a structured dictionary.
        
    #     Args:
    #         batch: Raw batch from dataloader
            
    #     Returns:
    #         Processed inputs dictionary
    #     """
    #     pixel_values, glor_values, masks, ids = [], [], [], []
    #     texts, glosses = [], []
    #     num_frames, glor_lengths, langs = [], [], []
    #     ex_lang_translations = []
        
    #     max_frame_len = self.max_frame_len

    #     for sample in batch:
    #         if sample['pixel_value'].shape[0] != 0:
    #             # Calculate number of frames after sampling
    #             nframe = math.ceil(sample['num_frames'] / self.frame_sample_rate)
    #             # nframe : nombre de frames après sous-échantillonnage (par exemple, si frame_sample_rate=2, on garde 1 frame sur 2).

    #             pval = sample['pixel_value'][::self.frame_sample_rate]
    #             # pval : tensor [nframe, feature_dim] (features visuels sous-échantillonnés).

    #             # Collect metadata
    #             ids.append(sample['id'])
    #             texts.append(sample['text'].lower())
    #             glosses.append(sample['gloss'])
    #             langs.append(sample['lang'])
                
    #             _ex_lang_trans = [
    #                 f"{sample['en_text']}={sample['text']}",
    #                 f"{sample['fr_text']}={sample['text']}",
    #                 f"{sample['es_text']}={sample['text']}"
    #             ]
    #             _ex_lang_trans = _ex_lang_trans[:self.num_in_context]
    #             ex_lang_translations.append(' '.join(_ex_lang_trans))
    #             # shape (au final) : [batch_size]
    #             # exp : [..., "hello=salut bonjour=salut hola=salut", ...]

    #             # Handle too long sequences with random cropping
    #             if nframe > max_frame_len:
    #                 nframe = max_frame_len
    #                 start_index = random.randint(0, pval.size(0) - max_frame_len)
    #                 pval = pval[start_index:start_index + max_frame_len]
    #                 # pval : tensor [max_frame_len, feature_dim] (features visuels sous-échantillonnés et recadrés si nécessaire).
                
    #             # Store processed visual features
    #             num_frames.append(nframe)
    #             pixel_values.append(pval)
                
    #             # Process glor values if available
    #             if sample['glor_value'] is not None:
    #                 if isinstance(sample['glor_value'], list):
    #                     glor_values.append(torch.cat(sample['glor_value'], dim=0))
    #                     glor_lengths.append(sum(len(g) for g in sample['glor_value']))
    #                 else:
    #                     glor_values.append(sample['glor_value'])
    #                     glor_lengths.append(len(sample['glor_value']))

    #     ex_lang_translations = derangement(ex_lang_translations)
        
        # Return structured dictionary
        # return {
        #     'pixel_values': pixel_values,  # [list of tensors, each tensor shape: [nframe_i, feature_dim]]  nframre_i <= max_frame_len
        #     'glor_values': glor_values,  # [list of tensors, each tensor shape: [glor_len_i, feature_dim]] glor_len_i <= max_glor_len
        #     'bool_mask_pos': masks,  # empty list for the moment !
        #     'ids': ids,  # [batch_size] => [list of str, each str is the id of the sample (the file_id pf the initial video)]
        #     'text': texts,  # [batch_size] => [list of str, each str is the text of the sample]
        #     'ex_lang_trans': ex_lang_translations,  # [batch_size] => [list of str, each str is the example translation in different languages]
        #     'gloss': glosses,  # [batch_size] => [list of str, each str is the gloss of the sample]
        #     'lang': langs,  # [batch_size] => [list of str, each str is the language of the sample]
        #     'num_frames': num_frames,  # [batch_size] => [list of int, each int is the number of frames after sampling]
        #     'glor_lengths': glor_lengths,  # [batch_size] => [list of int, each int is the length of the glor value for the sample]
        # }

    def visual_textual_align(self, visual_outputs: torch.Tensor, visual_masks: torch.Tensor, samples: Dict) -> torch.Tensor:
        """
        Calculate visual-textual alignment loss.
        
        Args:
            visual_outputs: Visual features
            visual_masks: Mask for visual features
            samples: Input samples
            
        Returns:
            Contrastive loss
        """
        with torch.no_grad():
            # Tokenize target texts
            output_tokens = self.t5_tokenizer(
                samples['text'],
                padding="longest",
                return_tensors="pt",
            ).to(self.device)
            # output_tokens.input_ids : [batch_size, max_txt_len]
            
            # Get text embeddings
            text_embeds = self.t5_model.encoder.embed_tokens(output_tokens.input_ids) # type: ignore
            # text_embeds : [batch_size, max_txt_len, t5_hidden_size]
            
        # text_embeds = F.normalize(text_embeds.mean(1), dim=-1)  # [B, t5_hidden]
        # if isinstance(self.t5_model, tuple):
        #     model = self.t5_model[0]
        # else:
        #     model = self.t5_model
        # model = cast(Union[T5ForConditionalGeneration, PeftModel], model)

        # text_embeds = model.encoder.embed_tokens(output_tokens.input_ids) # type: ignore

        #################################
        # cont_losses = []
        # logit_scale = self.logit_scale.exp()

        # se_pool = samples.get('_se_pool', None)
        # if se_pool is not None:
        #     img = F.normalize(se_pool, dim=-1)
        #     logits = torch.matmul(text_embeds, img.t()) * logit_scale
        #     cont_losses.append(self.contrast_w_se * clip_loss(logits))

        # pose_pool = samples.get('_pose_pool', None)
        # if pose_pool is not None:
        #     img = F.normalize(pose_pool, dim=-1)
        #     logits = torch.matmul(text_embeds, img.t()) * logit_scale
        #     cont_losses.append(self.contrast_w_pose * clip_loss(logits))

        # loss = sum(cont_losses) if len(cont_losses) > 0 else 0.0 * text_embeds.sum()
        #################################
        
        # Mean pooling for visual and text embeddings
        image_embeds = visual_outputs.mean(1)  # global pooling
        # image_embeds : [batch_size, feature_dim (adaptée à T5)]
        text_embeds = text_embeds.mean(1)  # global pooling
        # text_embeds : [batch_size, t5_hidden_size (adaptée à T5)]
        
        # Normalize features
        image_embeds = F.normalize(image_embeds, dim=-1)
        # image_embeds : [batch_size, feature_dim (adaptée à T5)] (normé)
        text_embeds = F.normalize(text_embeds, dim=-1)
        # text_embeds : [batch_size, t5_hidden_size] (normé)

        # Calculate cosine similarities with temperature scaling
        logit_scale = self.logit_scale.exp()
        logits_per_text = torch.matmul(text_embeds, image_embeds.t()) * logit_scale
        logits_per_image = logits_per_text.T

        # Calculate contrastive loss
        loss = clip_loss(logits_per_text)
        
        return loss

    def shared_step(self, inputs: Dict, split: str, batch_idx: int) -> Tuple[torch.Tensor, Dict]:
        """
        Shared logic for training, validation and testing steps.
        
        Args:
            inputs: Input dictionary
            split: Current split (train, val, test)
            batch_idx: Current batch index
            
        Returns:
            Tuple of (loss, log_dict)
        """
        # Prepare visual inputs and project to match text embedding dimensions
        visual_outputs, visual_masks = self.prepare_visual_inputs(inputs)
        # visual_outputs: [batch_size, max_seq_len, feature_dim (adaptée à T5 ou pas, ici oui !)]
        # visual_masks: [batch_size, max_seq_len] (1 for valid frames, 0 for padding)
        visual_outputs = self.fusion_proj(visual_outputs) # an MLP that Project visual features to match T5 model's hidden size
        # visual_outputs: [batch_size, max_seq_len, t5_hidden_size (adaptée à T5, ici c'est 2048 (self.t5_model.config.hidden_size))]
        
        # Initialize logging dictionary
        log_dict = {}
        
        # STEP 1: Determine training mode and prepare inputs accordingly
        if self.cross_modal_align:
            # For pure contrastive learning or warm-up phase
            if self.warm_up_steps is None and not self.combined_loss:
            # Mode 1 : Seulement contrastif, tout le temps
                # Pure contrastive learning mode
                with torch.no_grad():
                    input_embeds, input_masks, output_tokens, targets = self.prepare_inputs(
                        visual_outputs, visual_masks, inputs, split, batch_idx
                    )
                
                cont_loss = self.visual_textual_align(visual_outputs, visual_masks, inputs)
                log_dict[f"{split}/contra_loss"] = cont_loss
                loss = cont_loss
                
            elif self.warm_up_steps is not None and self.global_step <= self.warm_up_steps: #self.shared_step est une v ariable de la classe pl.LightingModule, et est gérée automatiquement par Pytorch Lighting !
            # Mode 2 : Warm-up contrastif (début de l'entraînement)
                # Warm-up phase with contrastive learning
                with torch.no_grad():
                    input_embeds, input_masks, output_tokens, targets = self.prepare_inputs(
                        visual_outputs, visual_masks, inputs, split, batch_idx
                    )
                
                cont_loss = self.visual_textual_align(visual_outputs, visual_masks, inputs)
                log_dict[f"{split}/contra_loss"] = cont_loss
                loss = cont_loss
                
            else:
            # Après warm-up : loss combinée (traduction + contrastif)
                # Combined loss mode (regular training + contrastive)
                input_embeds, input_masks, output_tokens, targets = self.prepare_inputs(
                    visual_outputs, visual_masks, inputs, split, batch_idx
                )
                
                # Forward pass through T5 model
                model = cast(Union[T5ForConditionalGeneration, PeftModel], self.t5_model)
                outputs = model(
                    inputs_embeds=input_embeds,
                    attention_mask=input_masks,
                    decoder_attention_mask=output_tokens.attention_mask,
                    labels=targets,
                    output_hidden_states=True,
                    return_dict=True
                )
                
                t5_loss = outputs.loss
                log_dict[f"{split}/loss"] = t5_loss
                
                # Add contrastive component if using combined loss
                cont_loss = self.visual_textual_align(visual_outputs, visual_masks, inputs)
                loss = t5_loss + self.alpha * cont_loss
                
                log_dict[f"{split}/contra_loss"] = cont_loss
                log_dict[f"{split}/combined_loss"] = loss
        else:
        # Mode standard : seulement loss de traduction
            # Standard training without contrastive learning
            input_embeds, input_masks, output_tokens, targets = self.prepare_inputs(
                visual_outputs, visual_masks, inputs, split, batch_idx
            )
            
            # Forward pass through T5 model
            model = cast(Union[T5ForConditionalGeneration, PeftModel], self.t5_model)
            outputs = model(
                inputs_embeds=input_embeds,
                attention_mask=input_masks,
                decoder_attention_mask=output_tokens.attention_mask,
                labels=targets,
                output_hidden_states=True,
                return_dict=True
            )
            
            loss = outputs.loss
            log_dict[f"{split}/loss"] = loss

        # STEP 2: Handle evaluation phase (validation/testing)
        if split != "train":
            # Prepare inputs for text generation
            input_embeds, input_masks, _, _ = self.prepare_inputs(
                visual_outputs, visual_masks, inputs, split, batch_idx
            )
            
            # Generate translations
            model = cast(Union[T5ForConditionalGeneration, PeftModel], self.t5_model)
            generated = model.generate(
                inputs_embeds=input_embeds,
                attention_mask=input_masks,
                num_beams=5,
                max_length=self.max_txt_len,
                top_p=0.9,
                do_sample=True,
            ) # type: ignore
            
            # Decode generated outputs and references
            generated_strings = self.t5_tokenizer.batch_decode(generated, skip_special_tokens=True)
            generated_strings = [gen.lower() for gen in generated_strings]
            
            ref_tokens = self.t5_tokenizer(
                inputs['text'], padding="longest", return_tensors="pt"
            ).to(self.device)
            reference_strings = self.t5_tokenizer.batch_decode(ref_tokens.input_ids, skip_special_tokens=True)
            reference_strings = [ref.lower() for ref in reference_strings]

            self.generated.extend(generated_strings)
            self.references.extend(reference_strings)
            
            # Calculate evaluation metrics
            # eval_res = evaluate_results(
            #     predictions=generated_strings,
            #     references=reference_strings,
            #     split=split,
            #     tokenizer='zh' if inputs['lang'][0] == 'Chinese' else '13a',
            #     device=self.device
            # )
            
            # Add evaluation results to logging
            # log_dict.update(eval_res)

        return loss, log_dict
    
    def on_train_epoch_end(self):
        torch.cuda.empty_cache()

    def on_validation_epoch_end(self) -> None:
        # Print some examples of generated translations and references with colors
        print("\n===== Validation Examples =====")
        for i in range(min(5, len(self.generated))):
            print(f"\033[94mReference: {self.references[i]}\033[0m")  # Blue color for references
            print(f"\033[92mGenerated: {self.generated[i]}\033[0m")    # Green color for generated
            print("-" * 50)
            
        # Calculate evaluation metrics
        eval_res = evaluate_results(
            predictions=self.generated,
            references=self.references,
            split='val',
            # tokenizer='zh' if outputs['lang'][0] == 'Chinese' else '13a',
            device=str(self.device)
        )
        
        # Add evaluation results to logging
        # log_dict.update(eval_res)

        self.log_dict(eval_res, sync_dist=True)

        self.set_container()

        torch.cuda.empty_cache()

    def on_test_epoch_end(self) -> None:
        # Print some examples of generated translations and references with colors
        print("\n===== Test Examples =====")
        for i in range(min(5, len(self.generated))):
            print(f"\033[94mReference: {self.references[i]}\033[0m")  # Blue color for references
            print(f"\033[92mGenerated: {self.generated[i]}\033[0m")    # Green color for generated
            print("-" * 50)
        
        # Calculate evaluation metrics
        eval_res = evaluate_results(
            predictions=self.generated,
            references=self.references,
            split='test',
            device=str(self.device)
        )
        
        # Add evaluation results to logging
        self.log_dict(eval_res, sync_dist=True)

        # Reset containers for the next epoch
        self.set_container()

        # Clear GPU cache
        torch.cuda.empty_cache()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), 
            lr=self.lr, 
            eps=1e-8, 
            weight_decay=0.01, 
            betas=(0.9, 0.98)
        )
        
        # Calculate total steps based on PyTorch Lightning trainer settings
        if hasattr(self.trainer, 'estimated_stepping_batches'):
            total_steps = self.trainer.estimated_stepping_batches
        else:
            # Fallback calculation if the attribute doesn't exist
            max_epochs = self.trainer.max_epochs or 1
            train_dataloader = self.trainer.train_dataloader
            if hasattr(train_dataloader, 'dataloader'):
                train_dataloader = getattr(train_dataloader, 'dataloader', train_dataloader)
            
            batches_per_epoch = int(len(train_dataloader))  # type: ignore
            total_steps = batches_per_epoch * max_epochs
            
            # Account for gradient accumulation if used
            if hasattr(self.trainer, 'accumulate_grad_batches'):
                total_steps = total_steps // self.trainer.accumulate_grad_batches
        
        warmup_steps = int(total_steps * 0.1)

        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=int(total_steps),
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }