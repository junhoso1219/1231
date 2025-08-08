import torch
def dsm_loss(model, x, sigma):
    B = x.size(0); z = torch.randn_like(x); y = x + sigma.view(B,1,1,1)*z
    s = model(y, sigma)
    return 0.5*(s + z / sigma.view(B,1,1,1)).pow(2).mean()
