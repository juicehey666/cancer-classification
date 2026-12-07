"""Four-zone anatomical heads over full-image ConvNeXt and Swin feature maps."""

from safetensors.torch import load_file
import timm
import torch
from torch import nn
from torch.nn import functional as F

from r6_e4v2_audit import BACKBONES, sha256, weight_path
from r6_e4_us_physics import pool_zones


def expand_rgb(stem):
    conv = nn.Conv2d(4, stem.out_channels, stem.kernel_size, stride=stem.stride,
                     padding=stem.padding, bias=stem.bias is not None)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, :3].copy_(stem.weight)
        if stem.bias is not None:
            conv.bias.copy_(stem.bias)
    assert torch.equal(conv.weight[:, :3], stem.weight)
    assert torch.count_nonzero(conv.weight[:, 3]) == 0
    return conv


def load_backbone(branch, pretrained):
    config = BACKBONES[branch]
    model = timm.create_model(config["model"], pretrained=False, drop_path_rate=.30)
    if pretrained:
        path = weight_path(branch)
        assert sha256(path) == config["sha256"]
        state = load_file(str(path))
        # The Swin archive includes deterministic buffers that current timm regenerates.
        if branch == "swin":
            for name, generated in model.named_buffers():
                if name in state and name.rsplit(".", 1)[-1] in {"relative_position_index", "attn_mask"}:
                    torch.testing.assert_close(state.pop(name).reshape_as(generated),
                                               generated, atol=0, rtol=0)
        model.load_state_dict(state, strict=True)
    model.head = nn.Identity()
    return model


def as_nchw(x, channels, side):
    if x.shape[1:] == (side, side, channels):
        x = x.permute(0, 3, 1, 2)
    assert x.shape[1:] == (channels, side, side), x.shape
    return x


class AnatomicalClassifier(nn.Module):
    def __init__(self, branch, pretrained=False):
        super().__init__()
        self.branch = branch
        self.size = BACKBONES[branch]["size"]
        self.backbone = load_backbone(branch, pretrained)
        if branch == "cnx":
            self.backbone.stem[0] = expand_rgb(self.backbone.stem[0])
            self.map_shapes = ((384, 32, 32), (768, 16, 16))
        else:
            self.backbone.patch_embed.proj = expand_rgb(self.backbone.patch_embed.proj)
            self.map_shapes = ((512, 24, 24), (1024, 12, 12))
        self.project_fine = nn.Conv2d(self.map_shapes[0][0], 256, 1)
        self.project_coarse = nn.Conv2d(self.map_shapes[1][0], 256, 1)
        self.fusion = nn.Sequential(nn.Conv2d(512, 256, 1), nn.GroupNorm(32, 256), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(1283), nn.Dropout(.35), nn.Linear(1283, 1))

    def maps(self, image):
        assert image.shape[1:] == (4, self.size, self.size), image.shape
        if self.branch == "cnx":
            fine = self.backbone.stem(image)
            for i in range(3):
                fine = self.backbone.stages[i](fine)
            coarse = self.backbone.stages[3](fine)
        else:
            fine = self.backbone.patch_embed(image)
            for i in range(3):
                fine = self.backbone.layers[i](fine)
            coarse = self.backbone.layers[3](fine)
            coarse = as_nchw(coarse, 1024, 12).permute(0, 2, 3, 1)
            coarse = self.backbone.norm(coarse)
            fine, coarse = as_nchw(fine, 512, 24), as_nchw(coarse, 1024, 12)
        assert (fine.shape[1:], coarse.shape[1:]) == self.map_shapes
        return fine, coarse

    def forward(self, image, box, valid, geo, permutation=None, lam=1.0):
        fine, coarse = self.maps(image)
        fine = self.project_fine(fine)
        coarse = F.interpolate(self.project_coarse(coarse), size=fine.shape[-2:],
                               mode="bilinear", align_corners=False)
        feature = fine + self.fusion(torch.cat((fine, coarse), dim=1))
        assert feature.shape[1:] == (256, *self.map_shapes[0][1:])
        intra, peri, post, ref = pool_zones(feature, box, valid, include_reference=True)
        z = torch.cat((intra, peri, post, intra - ref, post - ref, geo), dim=1)
        assert z.shape == (len(image), 1283)
        if permutation is not None:
            assert self.training
            z = lam * z + (1 - lam) * z[permutation]
        return self.head(z).squeeze(1)

    def layer_rates(self):
        new = [p for name, p in self.named_parameters() if not name.startswith("backbone.")]
        groups = {3e-4: new}
        if self.branch == "cnx":
            groups[3e-5] = list(self.backbone.parameters())
        else:
            rates = (1.5e-5, 2e-5, 2.5e-5, 3e-5)
            for name, param in self.backbone.named_parameters():
                if name.startswith("layers."):
                    level = int(name.split(".")[1])
                elif name.startswith("patch_embed."):
                    level = 0
                else:
                    assert name.startswith("norm."), name
                    level = 3
                groups.setdefault(rates[level], []).append(param)
        assert sum(map(len, groups.values())) == len(list(self.parameters()))
        return [{"params": params, "lr": lr} for lr, params in groups.items()]
