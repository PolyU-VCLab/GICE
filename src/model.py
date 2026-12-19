"""SD-Turbo backbone and trainable VAE skips."""
from contextlib import ExitStack

from torch import nn


def load_backbone(base_model, configs=None):
    """Load pretrained SD-Turbo once, or build offline from a full checkpoint."""
    from diffusers import AutoencoderKL, UNet2DConditionModel

    if configs is not None:
        return (AutoencoderKL.from_config(configs["vae"]),
                UNet2DConditionModel.from_config(configs["unet"]))
    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet")
    return vae, unet


class VAESkips(nn.Module):
    """Connect mirrored block inputs without replacing diffusers' forward methods."""

    def __init__(self, channels):
        super().__init__()
        enc_in = [channels[0], *channels[:-1]]
        dec_in = [channels[-1], *reversed(channels[1:])]
        self.convs = nn.ModuleList(
            nn.Conv2d(src, dst, 1, bias=False)
            for src, dst in zip(reversed(enc_in), dec_in)
        )
        for conv in self.convs:
            nn.init.constant_(conv.weight, 1e-5)

    def encode(self, vae, image):
        features = []

        def capture(module, args):
            features.append(args[0])

        with ExitStack() as stack:
            for block in vae.encoder.down_blocks:
                stack.callback(block.register_forward_pre_hook(capture).remove)
            # Decomposition works in RGB [0,1], the SD VAE expects [-1,1].
            posterior = vae.encode(2 * image - 1).latent_dist
        if len(features) != len(self.convs):
            raise RuntimeError("Unsupported VAE block layout or tiled/sliced VAE")
        # Reparameterized sampling gives both mean and log-variance a gradient.
        # At inference the posterior mode keeps repeated predictions deterministic.
        latent = posterior.sample() if self.training else posterior.mode()
        return latent * vae.config.scaling_factor, features

    def decode(self, vae, latent, features):
        def skip_hook(conv, feature):
            def add_skip(module, args):
                return (args[0] + conv(feature).to(args[0].dtype), *args[1:])
            return add_skip

        with ExitStack() as stack:
            for block, conv, feature in zip(vae.decoder.up_blocks, self.convs,
                                            reversed(features), strict=True):
                stack.callback(block.register_forward_pre_hook(skip_hook(conv, feature)).remove)
            sample = vae.decode(latent / vae.config.scaling_factor).sample
        return (sample * 0.5 + 0.5).clamp(0, 1)
