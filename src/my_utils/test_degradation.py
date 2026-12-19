"""Apply the same luminance-aware degradation used in triplet training."""
import argparse
from pathlib import Path

import torch
from torchvision.transforms.functional import to_pil_image, to_tensor
from PIL import Image

if __package__:
    from .RealESRGAN_Deg_Pipeline.Deg_pipeline import Degradation
else:
    from RealESRGAN_Deg_Pipeline.Deg_pipeline import Degradation


def process_images(input_dir, output_dir, device="cpu"):
    source, destination = Path(input_dir), Path(output_dir)
    if source.resolve() == destination.resolve():
        raise ValueError("Input and output directories must differ")
    destination.mkdir(parents=True, exist_ok=True)
    degrade = Degradation(scale=2, gt_size=480, use_sharp_gt=True, device=device)
    for path in sorted(source.iterdir()):
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif"}:
            with Image.open(path) as image:
                x = to_tensor(image.convert("RGB"))[None].to(device)
            result = degrade.forward_interface(x)[2]
            to_pil_image(result[0].cpu()).save(destination / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    process_images(**vars(parser.parse_args()))
