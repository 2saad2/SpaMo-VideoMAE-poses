import argparse
import os
import os.path as osp
import glob
import tqdm
import torch
import numpy as np
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, CLIPVisionModel

import sys
sys.path.append('./')

#######################################################"
import torch
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# #####################################################"

from utils.s2wrapper import forward as multiscale_forward
from utils.helpers import read_video, get_img_list


_GLOBAL_SEED = 0
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)


def _fmt_st(t) -> str:
    # format stable: 3 décimales, sans zéros superflus ni point final
    return ('{:.3f}'.format(float(t))).rstrip('0').rstrip('.')




class ViTFeatureReader(object):
    def __init__(
        self, 
        model_name='openai/clip-vit-large-patch14', 
        cache_dir=None,
        device="cpu", 
        s2_mode='s2wrapping',
        scales=[1, 2],
        nth_layer=-1
    ):
        self.s2_mode = s2_mode
        self.device = device
        self.scales = scales
        self.nth_layer = nth_layer
        
        # model = CLIPVisionModel.from_pretrained(
        #     model_name,
        #     output_hidden_states=True,
        #     cache_dir=cache_dir      # type: ignore[call-arg]
        # )
        ########################################################
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        model = CLIPVisionModel.from_pretrained(
            model_name,
            output_hidden_states=False,
            cache_dir=cache_dir,
            torch_dtype=dtype,          # << FP16 sur GPU
        )
        # model = model.to(device).eval()
        # self.model = model
        self.dtype = dtype
        ########################################################
        model = model.to(device)             # type: ignore[attr-defined]
        model = model.eval()

        self.model: CLIPVisionModel = model
        
        self.image_processor = AutoImageProcessor.from_pretrained(model_name)

    @torch.no_grad()
    def forward_features(self, inputs):
        # outputs = self.model(inputs).hidden_states
        # outputs = outputs[self.nth_layer]
        # return outputs
        # Si tu veux une autre couche que la dernière, on force la sortie des hidden_states
        need_all = (self.nth_layer is not None and self.nth_layer != -1)
        out = self.model(inputs, output_hidden_states=need_all)
        if need_all:
            return out.hidden_states[self.nth_layer]
        else:
            return out.last_hidden_state

    # @torch.no_grad()
    # def get_feats(self, video):
        # inputs = self.image_processor(list(video), return_tensors="pt").to(self.device).pixel_values # [batch_size(frames_nbr/batch == 32(default)), 3(RGB), 224(h), 224(w)]
        # if self.s2_mode == "s2wrapping":
        #     outputs = multiscale_forward(self.forward_features, inputs, scales=self.scales, num_prefix_token=1) # [ [batch_size, 2048(CLS1-CLS2)], 256*([batch_size, 1024(scale1)]) ]
        # else:
        #     outputs = self.forward_features(inputs)
        # return outputs[:, 0] # [batch_size, 2048(CLS1-CLS2)] => Tensor
    @torch.no_grad()
    def get_feats(self, video):
        # video: liste de PIL.Image
        inputs = self.image_processor(list(video), return_tensors="pt").pixel_values
        # Transfert + dtype
        inputs = inputs.to(device=self.device, dtype=self.dtype, non_blocking=True)
        # Autocast pour accélérer
        use_autocast = str(self.device).startswith("cuda")
        ctx = torch.cuda.amp.autocast(dtype=torch.float16) if use_autocast else torch.no_grad()
        with ctx:
            if self.s2_mode == "s2wrapping":
                outputs = multiscale_forward(self.forward_features, inputs, scales=self.scales, num_prefix_token=1)
            else:
                outputs = self.forward_features(inputs)
        return outputs[:, 0]



def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--anno_root', help='location of tsv files', required=True)
    parser.add_argument('--video_root', help='location of tsv files', required=True)
    parser.add_argument('--device', help='device to use', default='cuda:0')
    parser.add_argument('--s2_mode', default='')
    parser.add_argument('--scales', nargs='+', type=int, help='List of scales', default=[])
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--nth_layer', type=int, default=-1)
    parser.add_argument('--cache_dir', help='cache dir for model', default=None)
    parser.add_argument('--modes', nargs='+', default=['train','dev','test'],
                        choices=['train','dev','test'],
                        help='Which splits to run')
    ####################################################
    parser.add_argument('--frames_root', default=None,
                    help='Racine des frames (si présentes), ex: /home/nomaco/data/Datasets/How2Sign_frames')
    ####################################################
    
    parser.add_argument('--save_dir', help='where to save the output', required=True)
    parser.add_argument('--model_name', help='ViT model name', default='openai/clip-vit-large-patch14')

    return parser

# def get_iterator(args, mode):
#     batch_size = args.batch_size
    
#     data = np.load(os.path.join(args.anno_root, f'{mode}_info.npy'), allow_pickle=True).item()
#     num = len(data) - 1
#     ds_name = osp.split(args.anno_root)[-1]
#     reader = ViTFeatureReader(
#         args.model_name, 
#         device=args.device, 
#         s2_mode=args.s2_mode, 
#         scales=args.scales,
#         nth_layer=args.nth_layer,
#         cache_dir=args.cache_dir
#     )
    
#     def iterate():
#         for i in range(num):
#             fname = data[i]['folder']

#             # 
#             # fname = data[i]['folder']
#             postfix = ""
#             if args.s2_mode != "":
#                 postfix = f"_{args.s2_mode}"
#             fileid = data[i]['fileid']
#             save_path = osp.join(args.save_dir, f'vit_feat_{ds_name}', mode)
#             # postfix = f'_overlap-{args.overlap_size}'
#             out_file = osp.join(save_path, f'{fileid}{postfix}.npy')
#             if os.path.exists(out_file):
#                 continue  # Skip si déjà extrait
#             # 
            
#             if ds_name == 'Phoenix14T' or ds_name == 'CSL-Daily':
#                 image_list = get_img_list(ds_name, args.video_root, fname)
#                 # shape : [frames_nbr]
#                 # ['.../frame_0001.jpg', ..., '.../frame_0123.jpg']

#                 videos = [Image.open(image).convert('RGB') for image in image_list]
#                 # shape : [frames_nbr, 3(RGB), 210(h), 260(w)]

#                 video_feats = []
#                 for j in range(0, len(videos), batch_size):
#                     video_batch = videos[j:min(j + batch_size, len(videos))]
#                     # shape : [batch_size(frames_nbr/batch == 32(default)), 3(RGB), 210(h), 260(w)]

#                     feats = reader.get_feats(video_batch).cpu().numpy()
#                     video_feats.append(feats)
                
#                 yield np.concatenate(video_feats, axis=0), data[i]['fileid'], None
            
#             else:
#                 videos: list | None = None # annotation = init
#                 start_time: float | None = None

#                 if ds_name == 'How2Sign':
#                     start_time, end_time = data[i]['original_info']['START_REALIGNED'], data[i]['original_info']['END_REALIGNED']
#                     # [PATCH] joindre la racine vidéo
#                     video_path = osp.join(args.video_root, fname)
#                     videos = read_video(video_path, start_time=start_time, end_time=end_time)
            
#                 if videos is not None and len(videos) > 0:
#                     video_feats = []
#                     for j in range(0, len(videos), batch_size):
#                         video_batch = videos[j:min(j + batch_size, len(videos))]
#                         feats = reader.get_feats(video_batch).cpu().numpy()
#                         video_feats.append(feats)
#                     yield np.concatenate(video_feats, axis=0), data[i]['fileid'], str(start_time)
#                 else:
#                     yield [], data[i]['fileid'], str(start_time or "")
    
#     return iterate, num

################################  HERE  #####################################
def get_iterator(args, read_mode, save_mode):
    batch_size = args.batch_size

    # On lit les annotations avec le split "lecture" (read_mode)
    data = np.load(os.path.join(args.anno_root, f'{read_mode}_info.npy'),
                   allow_pickle=True).item()
    num = len(data) - 1
    ds_name = osp.split(args.anno_root)[-1]

    reader = ViTFeatureReader(
        args.model_name,
        device=args.device,
        s2_mode=args.s2_mode,
        scales=args.scales,
        nth_layer=args.nth_layer,
        cache_dir=args.cache_dir
    )

    def iterate():
        for i in range(num):
            fname = data[i]['folder']
            fileid = data[i]['fileid']

            save_path = osp.join(args.save_dir, f'vit_feat_{ds_name}', save_mode)

            postfix = ""
            if args.s2_mode != "":
                postfix = f"_{args.s2_mode}"
            if len(args.scales) == 3:
                postfix = f"{postfix}_large"

            # === CHANGEMENT #1: formater start_time de manière stable ===
            st_for_name = None
            if ds_name == 'How2Sign':
                st_raw = data[i]['original_info']['START_REALIGNED']
                st_for_name = _fmt_st(st_raw)

            name_with_st = (f"{fileid}_{st_for_name}{postfix}.npy"
                            if st_for_name is not None else
                            f"{fileid}{postfix}.npy")
            out_file = osp.join(save_path, name_with_st)
            if os.path.exists(out_file):
                continue

            videos = None
            start_time = None

            if ds_name in ('Phoenix14T', 'CSL-Daily'):
                image_list = get_img_list(ds_name, args.video_root, fname)
                videos = [Image.open(image).convert('RGB') for image in image_list]

            # elif ds_name == 'How2Sign':
            #     start_time = data[i]['original_info']['START_REALIGNED']
            #     end_time   = data[i]['original_info']['END_REALIGNED']
            #     video_rel = fname  # this is data[i]['folder']
            #     # If folder does NOT start with train/val/test, prefix with the read_mode split
            #     if not (video_rel.startswith('train/') or video_rel.startswith('val/') or video_rel.startswith('test/')):
            #         video_rel = f"{read_mode}/{video_rel}"

            #     video_path = osp.join(args.video_root, video_rel)
            #     videos = read_video(video_path, start_time=start_time, end_time=end_time)

            #################################################
            elif ds_name == 'How2Sign':
                start_time = data[i]['original_info']['START_REALIGNED']
                end_time   = data[i]['original_info']['END_REALIGNED']

                videos = None

                # 4.a) Essayer les frames si --frames_root est donné et le dossier existe
                frames_dir = None
                if args.frames_root is not None:
                    # Attention: pour How2Sign on sauvegarde sous m = train/dev/test (dev ≠ val)
                    frames_dir = osp.join(args.frames_root, save_mode, data[i]['fileid'])
                    if osp.isdir(frames_dir):
                        # lister jpg/png
                        jpgs = sorted(glob.glob(osp.join(frames_dir, "frame_*.jpg")))
                        pngs = sorted(glob.glob(osp.join(frames_dir, "frame_*.png")))
                        img_list = jpgs if len(jpgs) else pngs
                        if len(img_list):
                            videos = [Image.open(p).convert('RGB') for p in img_list]

                # 4.b) Sinon, fallback: lecture vidéo + découpe temporelle
                if videos is None:
                    video_rel = fname
                    if not video_rel.startswith(('train/', 'val/', 'test/')):
                        video_rel = f"{read_mode}/{video_rel}"   # << ajoute le split si absent
                    video_path = osp.join(args.video_root, video_rel)
                    videos = read_video(video_path, start_time=start_time, end_time=end_time)
            #################################################

            if videos is not None and len(videos) > 0:
                video_feats = []
                for j in range(0, len(videos), batch_size):
                    video_batch = videos[j:min(j + batch_size, len(videos))]
                    feats = reader.get_feats(video_batch).cpu().numpy()
                    video_feats.append(feats)
                # === CHANGEMENT #2: renvoyer la même chaîne formatée ===
                yield np.concatenate(video_feats, axis=0), fileid, (_fmt_st(start_time) if start_time is not None else None)
            else:
                yield [], fileid, (_fmt_st(start_time) if start_time is not None else None)


    return iterate, num

################################  HERE  #####################################

def main():
    parser = get_parser()
    args = parser.parse_args()
    for m in args.modes:
        ds_name = osp.split(args.anno_root)[-1]
        _model_name = os.path.split(args.model_name)[-1]
        fname = f'vit_feat_{ds_name}'
        
        os.makedirs(osp.join(args.save_dir, fname, m), exist_ok=True)
    
        if ds_name == 'How2Sign':
            if m == 'dev': _m = 'val'
            else: _m = m
        elif ds_name == 'NIASL2021':
            if m == 'dev': _m = 'validation' 
            else: _m = m
        else:
            _m = m

        # generator, num = get_iterator(args, _m)
        # iterator = generator()
        # _m = split utilisé pour LECTURE (val pour dev en H2S), m = split d’ÉCRITURE
        generator, num = get_iterator(args, read_mode=_m, save_mode=m)
        iterator = generator()


        for vit_feat in tqdm.tqdm(iterator, total=num):
            feats, id, st = vit_feat
            save_path = osp.join(args.save_dir, fname, m)
            
            postfix = ""
            if args.s2_mode != "":
                postfix = f"_{args.s2_mode}"
            if len(args.scales) == 3:
                postfix = f'{postfix}_large'
            if st is not None:
                postfix = f'_{st}{postfix}'
            
            np.save(osp.join(save_path, f'{id}{postfix}.npy'), feats)


if __name__ == "__main__":
    main()