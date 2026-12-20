import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ScaleInputs(BaseFeaturesExtractor):
    """Multiplies each input by a fixed number before the network, so small but important ones are not lost.

    It is saved inside the model, so evaluating, watching and exporting need nothing extra.
    """

    def __init__(self, observation_space, scale):
        super().__init__(observation_space, len(scale))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))

    def forward(self, inputs):
        return torch.clamp(inputs * self.scale, -5.0, 5.0)
