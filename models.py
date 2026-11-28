"""Model definitions. The CBM will be added here later."""
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Classifier(nn.Module):
    """ResNet-18 with a new fc head. `features()` returns the 512-d vector
    after global average pooling (the input to fc)."""

    feat_dim = 512

    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Identity()
        self.backbone = net
        self.fc = nn.Linear(self.feat_dim, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(x))


def load_classifier(ckpt_path, device="cpu") -> ResNet18Classifier:
    """Load a trained classifier in eval mode with all parameters frozen."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ResNet18Classifier(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def biomedclip_visual_state():
    """Image-tower weights of the pinned BiomedCLIP checkpoint (config.BIOMEDCLIP), from the local HF cache.
    Loaded with weights_only=True; the text tower is dropped."""
    from huggingface_hub import hf_hub_download
    import config as C
    p = hf_hub_download(C.BIOMEDCLIP["hf_repo"], "open_clip_pytorch_model.bin", revision=C.BIOMEDCLIP["revision"])
    sd = torch.load(p, map_location="cpu", weights_only=True)
    trunk = {k[len("visual.trunk."):]: v for k, v in sd.items() if k.startswith("visual.trunk.")}
    return trunk, sd["visual.head.proj.weight"]


class BiomedCLIPClassifier(nn.Module):
    """BiomedCLIP image tower: timm ViT-B/16 (CLS token, 768-d after the final LayerNorm) ->
    the checkpoint's linear projection 768 -> 512 (no bias) -> new fc head. `features()` = the 512-d
    projected embedding (same width as ResNet-18)."""

    feat_dim = 512

    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        import timm
        self.trunk = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, global_pool="token")
        self.proj = nn.Linear(768, self.feat_dim, bias=False)
        if pretrained:
            trunk, proj = biomedclip_visual_state()
            self.trunk.load_state_dict(trunk, strict=True)
            self.proj.weight.data.copy_(proj)
        self.fc = nn.Linear(self.feat_dim, num_classes)

    def set_trainable(self, unfreeze_last_blocks: int, train_proj: bool):
        """Freeze everything, then unfreeze the last N blocks (+ final norm if N > 0), proj, and fc."""
        for p in self.parameters():
            p.requires_grad_(False)
        n = len(self.trunk.blocks)
        if unfreeze_last_blocks >= n:
            self.trunk.requires_grad_(True)
        elif unfreeze_last_blocks > 0:
            for b in self.trunk.blocks[n - unfreeze_last_blocks:]:
                b.requires_grad_(True)
            self.trunk.norm.requires_grad_(True)
        self.proj.requires_grad_(train_proj)
        self.fc.requires_grad_(True)

    def backbone_params(self):
        return [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("fc.")]

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.trunk(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(x))


class ConceptBottleneck(nn.Module):
    """ResNet-18 -> 512-d features -> one linear+softmax head per concept ->
    concatenated concept probabilities -> linear diagnosis layer (sees only the probabilities).
    `features()` matches ResNet18Classifier, so the same SAE pipeline can read it."""

    feat_dim = 512

    def __init__(self, concept_sizes, num_classes: int, pretrained: bool = True):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Identity()
        self.backbone = net
        self.concept_sizes = list(concept_sizes)
        self.heads = nn.ModuleList([nn.Linear(self.feat_dim, k) for k in self.concept_sizes])
        self.dx = nn.Linear(sum(self.concept_sizes), num_classes)

    def features(self, x):
        return self.backbone(x)

    def concept_logits(self, f):
        return [h(f) for h in self.heads]

    @staticmethod
    def probs(logits):
        return torch.cat([l.float().softmax(1) for l in logits], 1)

    def forward(self, x):
        logits = self.concept_logits(self.features(x))
        return logits, self.dx(self.probs(logits))


def load_cbm(ckpt_path, device="cpu") -> ConceptBottleneck:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ConceptBottleneck(ckpt["concept_sizes"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class SparseAutoencoder(nn.Module):
    """x -> a = ReLU(W_enc x + b_enc) -> x_hat = W_dec a + b_dec.
    Inputs are expected already normalised (see train_sae.FeatureNorm).
    Unit j = (enc.weight[j], enc.bias[j], dec.weight[:, j])."""

    def __init__(self, d_in: int = 512, d_hidden: int = 4096):
        super().__init__()
        self.enc = nn.Linear(d_in, d_hidden)
        self.dec = nn.Linear(d_hidden, d_in)
        with torch.no_grad():
            # Start with decoder = encoder transpose, unit-norm columns.
            self.dec.weight.copy_(self.enc.weight.T)
            self.normalize_decoder()
            self.enc.bias.zero_()
            self.dec.bias.zero_()

    def encode(self, x):
        return torch.relu(self.enc(x))

    def forward(self, x):
        a = self.encode(x)
        return self.dec(a), a

    @torch.no_grad()
    def normalize_decoder(self):
        self.dec.weight /= self.dec.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
