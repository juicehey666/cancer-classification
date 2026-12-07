"""Posterior-extended ROI classifier with EVA-02 patch and CLS pooling."""

import torch
from torch import nn

from r6_e4_train_fullimg import load_backbone, main
from r6_e4_us_physics import pool_zones


class EVA02ROI(nn.Module):
    size = 448
    epochs = 25
    weight_decay = .05

    def __init__(self, pretrained):
        super().__init__()
        self.backbone = load_backbone("eva02", pretrained, drop_path_rate=.25)
        self.backbone.fc_norm = nn.Identity()
        self.backbone.set_grad_checkpointing(True)
        self.projection = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 192), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(963), nn.Dropout(.35), nn.Linear(963, 1))

    def forward(self, image, box, valid, geo):
        tokens = self.backbone.forward_features(image)
        assert tokens.shape[1:] == (1025, 768)
        spatial = tokens[:, 1:].transpose(1, 2).reshape(-1, 768, 32, 32)
        zones = pool_zones(spatial, box, valid, include_reference=False)
        cls, intra, peri, post = self.projection(torch.stack([tokens[:, 0], *zones], dim=1)).unbind(dim=1)
        return self.head(torch.cat([cls, intra, peri, post, intra-peri, geo], dim=1)).squeeze(1)

    def layer_rates(self):
        groups = {layer: [] for layer in range(13)}
        for name, parameter in self.backbone.named_parameters():
            if name.startswith("blocks."):
                layer = 1+int(name.split(".")[1])
            else:
                layer = 12 if name.startswith("norm.") else 0
            groups[layer].append(parameter)
        return [{"params": params, "lr": 3e-5*.75**(12-layer)}
                for layer, params in groups.items() if params] + [
            {"params": [*self.projection.parameters(), *self.head.parameters()], "lr": 4e-4}
        ]


if __name__ == "__main__":
    main(EVA02ROI, "eva02")
