"""Multi-budget logistic baseline using the same masked-loss training loop."""
import torch


class LinearBudgetPredictor(torch.nn.Module):
    def __init__(self, input_dim, num_budgets):
        super().__init__()
        self.network = torch.nn.Sequential(torch.nn.Linear(input_dim, num_budgets))

    def forward(self, features):
        return self.network(features)
