import torch
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    @torch.no_grad()
    def update(self, model):
        for n,p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n].lerp_(p.detach(), 1.0 - self.decay)
    def copy_to(self, model):
        for n,p in model.named_parameters():
            if p.requires_grad:
                p.data.copy_(self.shadow[n].data)
