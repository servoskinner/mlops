import torch
from torch import nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class VisionModel(nn.Module):
    def __init__(self, n_classes : int) -> None:
        super().__init__()

        self._nn = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.MaxPool2d(5),
            nn.ReLU(),

            nn.Conv2d(16, 48, 3, padding=1),
            nn.MaxPool2d(5),
            nn.ReLU(),

            nn.Conv2d(48, 144, 3, padding=1),
            nn.MaxPool2d(2),
            nn.ReLU(),

            nn.Conv2d(144, 1024, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), # -> Bx1024x1x1

            nn.Flatten(),
            nn.Linear(1024, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes)
        )

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        return self._nn(x)

MODEL = VisionModel(5)
try:
    MODEL.load_state_dict(torch.load("vision_model.pt", map_location=torch.device(DEVICE)))
    MODEL.to(DEVICE)
except:
    print("failed to load model")