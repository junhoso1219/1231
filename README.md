# Proximal-DSM: Alternating JKO-prox and DSM (σ²=τ)

This repository contains a **reference implementation** of *Proximal‑DSM*: we alternate (A) a **W₂‑prox update** (implemented as a differentiable **Sinkhorn** proximity loss) and (B) a **DSM** update, on the **same time scale** σ² = τ. 

Two tracks are included:
1. **CIFAR‑10**: practical surrogate JKO‑prox using **Sinkhorn divergence** between short‑run ALD samples and real images (feature‑free, pixel cost).
2. **Toy‑2D**: known target potential V for which we can compute the JKO step on particles.

## Quick start (CIFAR‑10)
```bash
conda create -n prox_dsm python=3.10 -y
conda activate prox_dsm
pip install -r requirements.txt

python -m proximal_dsm.main --data cifar10 --out ./runs/cifar10_proxdsm   --batch-size 128 --epochs 300 --eval-interval 2000 --num-samples 10000 --mixed
```

Baseline (no JKO‑prox):
```bash
python -m proximal_dsm.main --data cifar10 --out ./runs/cifar10_baseline   --batch-size 128 --epochs 300 --eval-interval 2000 --num-samples 10000 --no-prox --mixed
```

## Files
- `proximal_dsm/main.py` – training loop (alternating DSM ↔ Prox), evaluation (FID).
- `proximal_dsm/models/unet.py` – U‑Net score network with σ‑conditioning.
- `proximal_dsm/losses/dsm.py` – DSM loss (Vincent equivalence).
- `proximal_dsm/prox/sinkhorn_loss.py` – differentiable Sinkhorn divergence via **GeomLoss**.
- `proximal_dsm/samplers/ald.py` – ALD sampler with **gradient‑enabled unroll** for Prox steps.
- `proximal_dsm/data/datasets.py` – CIFAR‑10 loader.
- `proximal_dsm/metrics/fid_wrap.py` – FID (clean‑fid).
- `proximal_dsm/utils/{ema.py,seed.py,logger.py}` – utilities.
- `proximal_dsm/experiments/toy2d.py` – known‑V toy example (particles).
