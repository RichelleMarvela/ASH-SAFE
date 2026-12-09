"""Model definition extracted VERBATIM from 04_ashsafe_training_ablation_kd.ipynb (cell 12).
Only the import block and the IMAGENET constants (defined elsewhere in the notebook) were added. Do not edit: checkpoint
compatibility depends on the exact module/parameter names. The original notebook is untouched."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights, mobilenet_v3_large, MobileNet_V3_Large_Weights
from torchvision.models.feature_extraction import create_feature_extractor

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def match_size(x, ref):
    """Bilinear resize of x to the spatial size of ref. When the sizes already match (the normal case for 512x512 inputs) the result equals x exactly.
    It is written WITHOUT an `if` on tensor shapes so that torch.fx can trace the model (needed for INT8 quantisation in notebook 05)."""
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class UpBlock(nn.Module):
    """U-Net decoder stage: learned 2x up-sampling -> concat skip -> two 3x3 conv-BN-ReLU."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Sequential(nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
                                  nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([match_size(x, skip), skip], dim=1)
        return self.conv(x)


def _dw_sep(in_ch, out_ch):
    return nn.Sequential(nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False), nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class LiteUpBlock(nn.Module):
    """Same layout as UpBlock but both 3x3 convolutions are depth-wise separable (fewer parameters / FLOPs)."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Sequential(_dw_sep(out_ch + skip_ch, out_ch), _dw_sep(out_ch, out_ch))

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([match_size(x, skip), skip], dim=1)
        return self.conv(x)


def _discover_stride_nodes(seq, target_strides=(2, 4, 8, 16, 32), probe_size=224):
    cur, seen = torch.zeros(1, 3, probe_size, probe_size), {}
    with torch.no_grad():
        for idx, layer in enumerate(seq):
            cur = layer(cur); seen[idx] = (probe_size // cur.shape[-1], cur.shape[1])
    chosen = {}
    for ts in target_strides:
        c = [i for i, (s, _) in seen.items() if s == ts]
        if c:
            chosen[ts] = c[-1]
    return chosen


def build_resnet50_encoder(pretrained=True):
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None; loaded = False
    try:
        bb = resnet50(weights=weights); loaded = bool(pretrained)
    except Exception as e:
        print(f"[WARNING] pretrained ResNet50 weights unavailable ({type(e).__name__}); random initialisation. pretrained_loaded=False"); bb = resnet50(weights=None)
    enc = create_feature_extractor(bb, return_nodes={"relu": "s2", "layer1": "s4", "layer2": "s8", "layer3": "s16", "layer4": "s32"})
    with torch.no_grad():
        ch = {k: v.shape[1] for k, v in enc(torch.zeros(1, 3, 224, 224)).items()}
    return enc, ch, loaded


def build_mobilenet_encoder(pretrained=True):
    weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None; loaded = False
    try:
        bb = mobilenet_v3_large(weights=weights); loaded = bool(pretrained)
    except Exception as e:
        print(f"[WARNING] pretrained MobileNetV3 weights unavailable ({type(e).__name__}); random initialisation. pretrained_loaded=False"); bb = mobilenet_v3_large(weights=None)
    chosen = _discover_stride_nodes(bb.features)
    enc = create_feature_extractor(bb.features, return_nodes={f"{i}": f"s{s}" for s, i in chosen.items()})
    with torch.no_grad():
        ch = {k: v.shape[1] for k, v in enc(torch.zeros(1, 3, 224, 224)).items()}
    return enc, ch, loaded


class HandcraftedFeatures(nn.Module):
    """Fixed (non-learned) low-level features computed on the DENORMALISED [0,1] image.
    ch0 Sobel gradient magnitude  sqrt(gx^2+gy^2), Sobel kernels divided by 8 (so gx, gy are derivatives per pixel)
    ch1 Laplacian-of-Gaussian, sigma=1.5, 9x9 kernel, zero-mean, scale-normalised (x sigma^2), signed
    ch2 local standard deviation in a 5x5 window  sqrt(E[g^2]-E[g]^2)
    Computed on luma  g = 0.299 R + 0.587 G + 0.114 B.  Each channel is instance-standardised afterwards."""

    def __init__(self, sigma=1.5, size=9):
        super().__init__()
        sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.0
        self.register_buffer("sobel", torch.stack([sx, sx.t()]).unsqueeze(1))
        r = size // 2; yy, xx = torch.meshgrid(torch.arange(-r, r + 1.), torch.arange(-r, r + 1.), indexing="ij"); q = (xx ** 2 + yy ** 2) / (2 * sigma ** 2)
        log = (q - 1) * torch.exp(-q) / (math.pi * sigma ** 4); log = (log - log.mean()) * sigma ** 2
        self.register_buffer("log", log.view(1, 1, size, size)); self.pad_log = r
        self.register_buffer("luma", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)); self.norm = nn.InstanceNorm2d(3, affine=False)

    def forward(self, rgb01):
        with torch.autocast(device_type=rgb01.device.type, enabled=False):          # always fp32: the variance formula is not safe in fp16
            rgb01 = rgb01.float(); g = (rgb01 * self.luma.float()).sum(1, keepdim=True)         # .float(): buffers may have been cast to fp16 by model.half()
            gp = F.pad(g, (1, 1, 1, 1), mode="reflect"); gx, gy = F.conv2d(gp, self.sobel.float()).chunk(2, dim=1)
            sob = torch.sqrt(gx ** 2 + gy ** 2 + 1e-12)
            lg = F.conv2d(F.pad(g, (self.pad_log,) * 4, mode="reflect"), self.log.float())
            g64 = g.double()                                                              # float64: E[g^2]-E[g]^2 suffers cancellation in flat sky regions
            mu = F.avg_pool2d(F.pad(g64, (2, 2, 2, 2), mode="reflect"), 5, 1); mu2 = F.avg_pool2d(F.pad(g64 * g64, (2, 2, 2, 2), mode="reflect"), 5, 1)
            sd = torch.sqrt((mu2 - mu * mu).clamp(min=0) + 1e-12).float()
            return self.norm(torch.cat([sob, lg, sd], 1))


class ZeroInitFuse(nn.Module):
    """out = feat + Conv1x1(cat[feat, aux]); the 1x1 convolution starts at zero, so the fused model starts identical to the baseline."""

    def __init__(self, feat_ch, aux_ch):
        super().__init__()
        self.proj = nn.Conv2d(feat_ch + aux_ch, feat_ch, 1); nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)

    def forward(self, feat, aux):
        return feat + self.proj(torch.cat([feat, match_size(aux, feat)], 1))


class AuxBranch(nn.Module):
    """kind='handcrafted': Sobel/LoG/local-std maps.  kind='rgb': capacity-matched control (denormalised RGB, instance-standardised).
    Both: 3 -> Conv3x3/s2 (8) -> Conv3x3/s2 (16) with BN-ReLU, fused into the encoder skips at stride 2 and 4."""

    def __init__(self, kind, enc_channels, aux_c=8):
        super().__init__()
        self.kind = kind
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.maps = HandcraftedFeatures() if kind == "handcrafted" else nn.InstanceNorm2d(3, affine=False)
        self.stem2 = nn.Sequential(nn.Conv2d(3, aux_c, 3, 2, 1, bias=False), nn.BatchNorm2d(aux_c), nn.ReLU(inplace=True))
        self.stem4 = nn.Sequential(nn.Conv2d(aux_c, 2 * aux_c, 3, 2, 1, bias=False), nn.BatchNorm2d(2 * aux_c), nn.ReLU(inplace=True))
        self.fuse2 = ZeroInitFuse(enc_channels["s2"], aux_c); self.fuse4 = ZeroInitFuse(enc_channels["s4"], 2 * aux_c)

    def input_maps(self, x_norm):
        rgb01 = (x_norm * self.std + self.mean).clamp(0, 1)                 # undo the ImageNet normalisation
        return self.maps(rgb01)

    def forward(self, x_norm, feats):
        m = self.input_maps(x_norm); a2 = self.stem2(m.to(self.stem2[0].weight.dtype)); a4 = self.stem4(a2)
        feats = dict(feats); feats["s2"] = self.fuse2(feats["s2"], a2); feats["s4"] = self.fuse4(feats["s4"], a4)
        return feats


class UNetSegModel(nn.Module):
    """Output: raw logits [B,1,out_size,out_size]. encoder in {resnet50, mobilenet_v3_large}; aux in {none, handcrafted, rgb}; decoder in {standard, lite}."""

    def __init__(self, encoder_name, pretrained=True, aux="none", decoder="standard", out_size=512):
        super().__init__()
        self.encoder_name, self.aux_kind, self.decoder_kind, self.out_size = encoder_name, aux, decoder, out_size
        if encoder_name == "resnet50":
            self.encoder, self.enc_channels, self.pretrained_loaded = build_resnet50_encoder(pretrained)
        elif encoder_name == "mobilenet_v3_large":
            self.encoder, self.enc_channels, self.pretrained_loaded = build_mobilenet_encoder(pretrained)
        else:
            raise ValueError(f"unknown encoder {encoder_name}")
        ch = self.enc_channels; Up = LiteUpBlock if decoder == "lite" else UpBlock
        self.aux = AuxBranch(aux, ch) if aux in ("handcrafted", "rgb") else None
        self.center = nn.Sequential(nn.Conv2d(ch["s32"], ch["s32"], 3, padding=1), nn.BatchNorm2d(ch["s32"]), nn.ReLU(inplace=True))
        self.up16, self.up8, self.up4, self.up2, self.up1 = Up(ch["s32"], ch["s16"], 256), Up(256, ch["s8"], 128), Up(128, ch["s4"], 64), Up(64, ch["s2"], 32), Up(32, 0, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def extract_features(self, x):
        """Multi-scale deep features {s2, s4, s8, s16, s32} (after optional fusion of the auxiliary branch)."""
        f = self.encoder(x)
        return self.aux(x, f) if self.aux is not None else f

    def forward(self, x):
        f = self.extract_features(x); y = self.center(f["s32"])
        y = self.up16(y, f["s16"]); y = self.up8(y, f["s8"]); y = self.up4(y, f["s4"]); y = self.up2(y, f["s2"]); y = self.up1(y, None)
        y = self.head(y)
        return F.interpolate(y, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)      # identity for 512x512 inputs


ARCH_SPECS = {   # architecture catalogue (kwargs of UNetSegModel); an experiment refers to one of these
    "unet_resnet50":                dict(encoder_name="resnet50", aux="none", decoder="standard"),
    "unet_mnv3":                    dict(encoder_name="mobilenet_v3_large", aux="none", decoder="standard"),
    "unet_mnv3_lite":               dict(encoder_name="mobilenet_v3_large", aux="none", decoder="lite"),
    "unet_mnv3_handcrafted":        dict(encoder_name="mobilenet_v3_large", aux="handcrafted", decoder="standard"),
    "unet_mnv3_rgbcontrol":         dict(encoder_name="mobilenet_v3_large", aux="rgb", decoder="standard"),
}


def build_arch(arch_id, pretrained=True):
    return UNetSegModel(pretrained=pretrained, **ARCH_SPECS[arch_id])


def arch_fingerprint(model):
    """Hash of (parameter/buffer names, shapes) of the model. Independent of weights and of cosmetic code changes."""
    return canon_hash([(k, list(v.shape)) for k, v in model.state_dict().items()])


def count_params(model):
    tot = sum(p.numel() for p in model.parameters()); tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": tot, "trainable_params": tr}


def fp32_size_mb(model):
    return (sum(p.numel() * p.element_size() for p in model.parameters()) + sum(b.numel() * b.element_size() for b in model.buffers())) / 2 ** 20
