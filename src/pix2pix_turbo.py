"""GICE with a shared exposure decomposition and a one-step SD-Turbo backbone."""
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .adaptive_composition import AdaptiveInjection, ConditionEncoder, ExposureDecomposition
    from .model import load_backbone, VAESkips
else:
    from adaptive_composition import AdaptiveInjection, ConditionEncoder, ExposureDecomposition
    from model import load_backbone, VAESkips


class Pix2Pix_Turbo(nn.Module):
    FORMAT = "gice-adaptive-full-v2"

    def __init__(self, pretrained_name=None, pretrained_path=None,
                 decomp_channels=64, condition_channels=(32, 64, 96, 128)):
        super().__init__()
        checkpoint = None
        if pretrained_path:
            checkpoint = torch.load(pretrained_path, map_location="cpu", weights_only=True, mmap=True)
            if checkpoint.get("format") != self.FORMAT:
                raise ValueError("Expected a full GICE v2 checkpoint. Retinex and v1 LoRA "
                                 "checkpoints do not contain the full model.")
            config = checkpoint["config"]
            decomp_channels = config["decomp_channels"]
            condition_channels = config["condition_channels"]
            pretrained_name = pretrained_name or config["base_model"]

        base_model = str(pretrained_name or "stabilityai/sd-turbo")
        self.config = dict(base_model=base_model,
                           decomp_channels=decomp_channels, condition_channels=tuple(condition_channels))
        configs = checkpoint["backbone_configs"] if checkpoint is not None else None
        self.vae, self.unet = load_backbone(base_model, configs)

        self.skips = VAESkips(self.vae.config.block_out_channels)
        self.learnable_prompt = nn.Parameter(torch.randn(1, 77, self.unet.config.cross_attention_dim))
        self.register_buffer("timesteps", torch.tensor([1], dtype=torch.long), persistent=False)
        self.decomposition = ExposureDecomposition(decomp_channels)
        self.encoder_e = ConditionEncoder(condition_channels)
        self.encoder_c = ConditionEncoder(condition_channels)
        self.injections = nn.ModuleList(
            AdaptiveInjection(width, hidden)
            for width, hidden in zip(condition_channels, self.unet.config.block_out_channels,
                                     strict=True)
        )
        if checkpoint is not None:
            self.load_state_dict(checkpoint["state_dict"], strict=True)
        # Diffusers loads pretrained components in eval mode by default.
        self.requires_grad_(True)
        self.train()

    def set_train(self):
        return self.train()

    def set_eval(self):
        return self.eval()

    def _predict_noise(self, z, exposure, content):
        def injection_hook(layer, e, c):
            def inject(module, args, output):
                # Keep the original skip tuple. Update the main hidden stream.
                hidden, residuals = output
                return layer(hidden, e, c), residuals
            return inject

        with ExitStack() as stack:
            for block, layer, e, c in zip(self.unet.down_blocks, self.injections,
                                           self.encoder_e(exposure), self.encoder_c(content),
                                           strict=True):
                handle = block.register_forward_hook(injection_hook(layer, e, c))
                stack.callback(handle.remove)
            prompt = self.learnable_prompt.expand(z.shape[0], -1, -1)
            return self.unet(z, self.timesteps, encoder_hidden_states=prompt).sample

    def forward(self, image_i, image_j=None):
        """Return RGB [0,1] for one input, or a dict for triplet supervision."""
        if image_i.ndim != 4 or image_i.size(1) != 3 or any(d % 8 for d in image_i.shape[-2:]):
            raise ValueError("Expected BCHW RGB with height and width divisible by 8")
        if image_j is not None and image_j.shape != image_i.shape:
            raise ValueError("The two exposures must be spatially aligned")

        e_i, c_i = self.decomposition(image_i)
        z, features = self.skips.encode(self.vae, image_i)
        epsilon = self._predict_noise(z, e_i, c_i)
        enhanced = self.skips.decode(self.vae, z - epsilon, features)
        if image_j is None:
            return enhanced
        e_j, c_j = self.decomposition(image_j)
        return {"enhanced": enhanced, "E_i": e_i, "C_i": c_i, "E_j": e_j, "C_j": c_j}

    def save_model(self, outf):
        """Save both backbone architectures, all parameters and persistent buffers."""
        path = Path(outf)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        configs = {"vae": dict(self.vae.config), "unet": dict(self.unet.config)}
        # Let torch.save stream storages instead of cloning the entire network to CPU.
        try:
            torch.save({"format": self.FORMAT, "config": self.config,
                        "backbone_configs": configs, "state_dict": self.state_dict()}, temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
