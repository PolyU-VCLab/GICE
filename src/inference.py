"""Single-exposure GICE inference."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision.transforms.functional import to_pil_image

from my_utils.training_utils import IMAGE_EXTENSIONS, read_rgb
from pix2pix_turbo import Pix2Pix_Turbo


@torch.inference_mode()
def enhance(model, image, size=0):
    """Use original size by default, padding the right and bottom for the VAE."""
    x = image[None]
    if size:
        x = F.interpolate(x, (size, size), mode="bicubic", antialias=True,
                          align_corners=False).clamp(0, 1)
    h, w = x.shape[-2:]
    x = F.pad(x, (0, -w % 8, 0, -h % 8), mode="replicate")
    output = model(x)
    return output[0, :, :h, :w].float().cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("result"))
    parser.add_argument("--model_path", required=True, help="Full GICE v2 checkpoint")
    parser.add_argument("--size", type=int, default=0, help="Square resize, 0 keeps input size")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.size < 0 or args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("Use a nonnegative size and a separate output directory")
    paths = sorted(p for p in args.input_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        parser.error("No input images found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = Pix2Pix_Turbo(pretrained_path=args.model_path).to(args.device).eval()
    for path in paths:
        result = enhance(model, read_rgb(path).to(args.device), args.size)
        to_pil_image(result).save(args.output_dir / path.name)
        print(args.output_dir / path.name)


if __name__ == "__main__":
    main()
