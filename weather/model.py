from torch import nn

from weather.data import FEATURE_COLUMNS, TARGET_COLUMNS


class TempRegressor(nn.Module):
    def __init__(self, input_dim=len(FEATURE_COLUMNS)):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, len(TARGET_COLUMNS)),
        )

    def forward(self, x):
        return self.model(x)
