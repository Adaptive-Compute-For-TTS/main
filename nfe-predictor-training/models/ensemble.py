"""Probability averaging of the same three independently trained MLPs."""
import torch
from torch import nn
from models.mlp import PatchNFEPredictor


class SeedEnsemble(nn.Module):
    def __init__(self, input_dim, output_dim=9, hidden_dims=(64, 32)):
        super().__init__()
        self.members = nn.ModuleList([PatchNFEPredictor(input_dim, output_dim, hidden_dims=hidden_dims) for _ in range(3)])

    def forward(self, inputs):
        probability = torch.stack([member(inputs).sigmoid() for member in self.members]).mean(dim=0)
        return torch.logit(probability.clamp(1e-7, 1-1e-7))
