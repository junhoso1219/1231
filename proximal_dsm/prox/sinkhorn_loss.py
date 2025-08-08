import torch
from geomloss import SamplesLoss

class SinkhornW2Loss(torch.nn.Module):
    def __init__(self, blur=0.01, scaling=0.9, backend='tensorized'):
        super().__init__()
        # cost = squared Euclidean; Sinkhorn divergence is unbiased OT_ε - 1/2 self terms
        self.loss = SamplesLoss(loss='sinkhorn', p=2, blur=blur, scaling=scaling, backend=backend)
    def forward(self, x, y):
        # x,y: (B,C,H,W) in [-1,1]; flatten to point clouds
        B = x.size(0); x_flat = x.view(B, -1); y_flat = y.view(B, -1)
        return self.loss(x_flat, y_flat)
