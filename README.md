# SLT Mono (legacy) — Phoenix14T + (VideoMAE **ou** Poses)

Version mono-dataset (Phoenix14T). Le flux spatio-temporel peut être **VideoMAE** ou **poses** selon `configs/finetune.yaml`:
- `poses_config: false` → VideoMAE (`mae_feat_*`)
- `poses_config: true`  → Poses (features `.npz` issues de RTMPose + postprocess + motion)

## 1) Environnement

```bash
python -m venv .venv && source .venv/bin/activate   # (Linux/macOS)
# pip install -r requirements.txt
pip install -r requirements.txt
