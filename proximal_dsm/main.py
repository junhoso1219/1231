import os, math, argparse
import numpy as np
import torch
from torch.cuda.amp import autocast, GradScaler
from torchvision.utils import save_image
from tqdm import tqdm

from proximal_dsm.data.datasets import make_cifar10
from proximal_dsm.models.unet import UNet
from proximal_dsm.losses.dsm import dsm_loss
from proximal_dsm.prox.sinkhorn_loss import SinkhornW2Loss
from proximal_dsm.samplers.ald import ald_unroll, ald_sample
from proximal_dsm.metrics.fid_wrap import compute_fid
from proximal_dsm.utils.seed import set_seed
from proximal_dsm.utils.ema import EMA
from proximal_dsm.utils.logger import SimpleLogger, LogEntry

def make_sigmas(sigma_min, sigma_max=0.5, K=32):
    return np.geomspace(sigma_max, max(sigma_min, 1e-4), K)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='cifar10')
    parser.add_argument('--data-root', type=str, default='./data')
    parser.add_argument('--out', type=str, default='./runs/cifar10_proxdsm')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--ema', type=float, default=0.999)
    parser.add_argument('--mixed', action='store_true')
    parser.add_argument('--eval-interval', type=int, default=2000)
    parser.add_argument('--num-samples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    # Prox-DSM knobs
    parser.add_argument('--no-prox', action='store_true', help='disable JKO-prox loss (baseline DSM)')
    parser.add_argument('--sigma-max', type=float, default=0.5)
    parser.add_argument('--sigma-min', type=float, default=0.05)
    parser.add_argument('--steps-per-sigma', type=int, default=2)
    parser.add_argument('--ald-stepsize-rel', type=float, default=0.1)
    parser.add_argument('--prox-weight', type=float, default=1.0, help='lambda for prox loss')
    parser.add_argument('--sinkhorn-blur', type=float, default=0.01)
    parser.add_argument('--sinkhorn-scaling', type=float, default=0.9)
    args = parser.parse_args()

    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out, exist_ok=True)

    # Data
    dl_train, dl_test = make_cifar10(args.batch_size, root=args.data_root)
    dataset_name, dataset_split, dataset_res = 'cifar10', 'test', 32

    # Model + EMA
    model = UNet().to(device)
    model_ema = UNet().to(device); model_ema.load_state_dict(model.state_dict())
    ema = EMA(model, decay=args.ema)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.mixed)

    # Prox loss
    prox_loss_fn = SinkhornW2Loss(blur=args.sinkhorn_blur, scaling=args.sinkhorn_scaling)

    logger = SimpleLogger(args.out)
    global_step = 0

    for epoch in range(args.epochs):
        pbar = tqdm(dl_train, desc=f"Epoch {epoch}")
        for x_real, _ in pbar:
            x_real = x_real.to(device, non_blocking=True)
            B = x_real.size(0)
            # Draw sigma for DSM from LogUniform[sigma_min, sigma_max]
            sigma = torch.exp(torch.empty(B, device=device).uniform_(np.log(args.sigma_min), np.log(args.sigma_max)))

            with autocast(enabled=args.mixed):
                loss_dsm = dsm_loss(model, x_real, sigma)

            loss_prox = torch.tensor(0.0, device=device)
            if not args.no_prox and (global_step % 2 == 0):
                # A-step: short-run ALD with grad to form model samples, then Sinkhorn W2 to real batch
                sigmas = make_sigmas(args.sigma_min, args.sigma_max, K=8)
                x_fake = ald_unroll(model, sigmas=list(sigmas), steps_per_sigma=args.steps_per_sigma,
                                    step_size_rel=args.ald_stepsize_rel, shape=x_real.shape, device=device)
                # Sinkhorn divergence as W2-prox, scaled by 1/(2 tau) with tau = sigma_min^2
                tau = args.sigma_min * args.sigma_min
                loss_prox = (1.0/(2.0*tau)) * prox_loss_fn(x_fake, x_real)

            # Alternate updates: even step -> prox, odd step -> DSM (still include DSM each step for stability)
            loss = loss_dsm + args.prox_weight * loss_prox

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()

            ema.update(model); model_ema.load_state_dict({k: ema.shadow[k] for k in ema.shadow})

            # Periodic evaluation
            if global_step % args.eval_interval == 0 and global_step > 0:
                model_ema.eval()
                gen_dir = os.path.join(args.out, f"samples/step_{global_step}")
                os.makedirs(gen_dir, exist_ok=True)
                with torch.no_grad():
                    sigmas = make_sigmas(args.sigma_min, args.sigma_max, K=32)
                    batches = math.ceil(args.num_samples / args.batch_size)
                    n_saved = 0
                    for _ in tqdm(range(batches), desc='Sampling'):
                        imgs = ald_sample(model_ema, sigmas=list(sigmas), steps_per_sigma=3, step_size_rel=args.ald_stepsize_rel,
                                          shape=(args.batch_size, 3, dataset_res, dataset_res), device=device)
                        imgs = (imgs.clamp(-1,1) + 1)/2.0
                        for i in range(imgs.size(0)):
                            if n_saved >= args.num_samples: break
                            save_image(imgs[i], os.path.join(gen_dir, f"{n_saved:06d}.png"))
                            n_saved += 1
                        if n_saved >= args.num_samples: break
                fid_val = compute_fid(gen_dir, dataset_name, dataset_split, dataset_res)
                entry = LogEntry(step=global_step, phase='prox' if (not args.no_prox) else 'baseline',
                                 loss=float(loss.item()), dsm_loss=float(loss_dsm.item()), prox_loss=float(loss_prox.item() if torch.is_tensor(loss_prox) else 0.0),
                                 fid=float(fid_val), sigma_min=float(args.sigma_min), sigma_max=float(args.sigma_max), tau=float(args.sigma_min**2), lr=float(opt.param_groups[0]['lr']))
                logger.log(entry)
                pbar.set_postfix(loss=float(loss.item()), dsm=float(loss_dsm.item()), prox=float(loss_prox.item() if torch.is_tensor(loss_prox) else 0.0), fid=float(fid_val))

            global_step += 1

    logger.close()

if __name__ == '__main__':
    main()
