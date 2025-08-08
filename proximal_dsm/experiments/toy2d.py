# Minimal toy-2D: particle JKO-prox towards known V (mixture of Gaussians).
import torch, math, argparse
import matplotlib.pyplot as plt
from geomloss import SamplesLoss

def logp_mixgauss(x):
    # two Gaussians centered at (-2,0) and (2,0)
    logp1 = -0.5*((x[:,0]+2)**2 + (x[:,1])**2)
    logp2 = -0.5*((x[:,0]-2)**2 + (x[:,1])**2)
    maxv = torch.maximum(logp1, logp2)
    return maxv + torch.log(0.5*torch.exp(logp1-maxv) + 0.5*torch.exp(logp2-maxv))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=2048)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--tau', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=0.5)
    args = parser.parse_args()
    x = torch.randn(args.n,2)*3.0  # current μ particles
    x.requires_grad_(True)
    opt = torch.optim.Adam([x], lr=args.lr)
    sink = SamplesLoss("sinkhorn", p=2, blur=0.05, scaling=0.9)
    for t in range(args.steps):
        # ν is x (we move particles directly)
        energy = -logp_mixgauss(x).mean()  # Eν[V]
        prox = (1.0/(2.0*args.tau)) * sink(x, x.detach())  # small-displacement approx ~ ||x - x_old||^2 (degenerate)
        loss = energy + prox
        opt.zero_grad(); loss.backward(); opt.step()
        if t%50==0: print(t, float(loss.item()))
    plt.figure(); plt.scatter(x[:,0].detach(), x[:,1].detach(), s=2, alpha=0.5); plt.title("Particles after JKO-prox"); plt.savefig("toy2d.png")

if __name__ == '__main__':
    main()
