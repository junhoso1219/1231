import torch

def ald_unroll(model, sigmas, steps_per_sigma, step_size_rel, shape, device='cuda', clamp=(-1,1)):
    # Gradient-enabled ALD unroll (no @torch.no_grad)
    x = torch.randn(shape, device=device) * sigmas[0]
    for sigma in sigmas:
        alpha = (step_size_rel * sigma * sigma)
        for _ in range(steps_per_sigma):
            score = model(x, torch.full((shape[0],), sigma, device=device))
            x = x + alpha * score + torch.sqrt(torch.tensor(2.0*alpha, device=device)) * torch.randn_like(x)
            if clamp is not None: x = x.clamp(clamp[0], clamp[1])
    return x

@torch.no_grad()
def ald_sample(model, sigmas, steps_per_sigma, step_size_rel, shape, device='cuda', clamp=(-1,1)):
    x = torch.randn(shape, device=device) * sigmas[0]
    for sigma in sigmas:
        alpha = (step_size_rel * sigma * sigma)
        for _ in range(steps_per_sigma):
            x = x + alpha * model(x, torch.full((shape[0],), sigma, device=device)) + torch.sqrt(torch.tensor(2.0*alpha, device=device)) * torch.randn_like(x)
            if clamp is not None: x = x.clamp(clamp[0], clamp[1])
    return x
