# configs/mmpose/rtmpose_wb256_identity.py
# --------------------------------------------------------
# But : charger RTMPose Whole-Body, mais NE RIEN prétraiter
# (nos crops .npz sont déjà RGB + float + normalisés mean/std)
# --------------------------------------------------------

# Remplace par le chemin réel de ta config de base MMPose
# Exemples (à adapter à ton repo) :
# _base_ = 'third_party/mmpose/configs/rtmpose/wholebody_2d_keypoint/rtmpose-m-wholebody-256x256.py'
# ou
# _base_ = 'mmpose/configs/rtmpose/rtmpose-m-wholebody-256x256.py'
_base_ = "/home/nomaco/saad/SpaMo/third_party/mmpose/configs/wholebody_2d_keypoint/rtmpose/coco-wholebody/rtmpose-m_8xb64-270e_coco-wholebody-256x192.py"

# # Préprocesseur "identité"
# data_preprocessor = dict(
#     type='PoseDataPreprocessor',
#     mean=[0.0, 0.0, 0.0],
#     std=[1.0, 1.0, 1.0],
#     bgr_to_rgb=False,     # nos .npz sont déjà en RGB
#     pad_size_divisor=1
# )

data_preprocessor = dict(
    type='PoseDataPreprocessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,     # MMPose convertit BGR->RGB avant normalisation
    pad_size_divisor=1
)


# (optionnel) alléger hooks
default_hooks = dict(checkpoint=None)
