"""Triplet sampling from aligned multi-exposure sequences."""
import argparse
from pathlib import Path
import random

from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def parse_args_paired_training(input_args=None):
    parser = argparse.ArgumentParser(description="Train GICE on exposure triplets")
    parser.add_argument("--input_folder", required=True)
    parser.add_argument("--gt_folder", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--train_image_prep", default="resize_256")
    parser.add_argument("--no_degradation", action="store_true",
                        help="Use already degraded MES images as provided")
    parser.add_argument("--pretrained_model_name_or_path", help="SD-Turbo directory or Hub ID")
    parser.add_argument("--pretrained_path", help="Initialize from a full GICE v2 checkpoint")
    parser.add_argument("--decomp_channels", type=int, default=64)
    parser.add_argument("--condition_channels", type=int, nargs=4, default=[32, 64, 96, 128])
    parser.add_argument("--kappa", type=float, default=10.)
    parser.add_argument("--lambda_smooth", type=float, default=.1)
    parser.add_argument("--lambda_con", type=float, default=1.)
    parser.add_argument("--lambda_enh", type=float, default=1.)
    parser.add_argument("--lambda_lpips", type=float, default=1.,
                        help="Weight of the LPIPS term in SD-Turbo finetuning")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_batch_size", type=int, default=2, help="Per process")
    parser.add_argument("--max_train_steps", type=int, default=500_000)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lr_scheduler", default="cosine")
    parser.add_argument("--lr_warmup_steps", type=int, default=10_000)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--adam_beta1", type=float, default=.9)
    parser.add_argument("--adam_beta2", type=float, default=.999)
    parser.add_argument("--adam_weight_decay", type=float, default=.01)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.)
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--report_to", default=None)
    parser.add_argument("--tracker_project_name", default="gice")
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default=None)
    parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")
    args = parser.parse_args(input_args)
    if min(args.train_batch_size, args.max_train_steps, args.checkpointing_steps,
           args.gradient_accumulation_steps, args.decomp_channels,
           *args.condition_channels) < 1:
        parser.error("Sizes, steps and channel counts must be positive")
    if min(args.kappa, args.lambda_smooth, args.lambda_con, args.lambda_enh,
           args.lambda_lpips, args.lr_warmup_steps) < 0:
        parser.error("Loss coefficients, kappa and warmup must be nonnegative")
    return args


def read_rgb(path):
    with Image.open(path) as im:
        return to_tensor(im.convert("RGB"))


def transform_triplet(images, prep):
    """One resize/crop/flip decision for the two exposures and their pseudo-GT."""
    if prep == "no_resize":
        if any(d % 8 for d in images.shape[-2:]):
            raise ValueError("no_resize requires height and width divisible by 8")
        return images
    crop = prep == "resize_286_randomcrop_256x256_hflip"
    if crop:
        size = 286
    elif prep in ("resize_256", "resize_256x256"):
        size = 256
    elif prep in ("resized_crop_512", "resize_512", "resize_512x512"):
        size = 512
    else:
        raise ValueError(f"Unsupported train_image_prep: {prep}")
    images = F.interpolate(images, (size, size), mode="bicubic",
                           align_corners=False, antialias=True).clamp(0, 1)
    if crop:
        top, left = random.randint(0, 30), random.randint(0, 30)
        images = images[..., top:top + 256, left:left + 256]
        if random.random() < .5:
            images = images.flip(-1)
    return images


class ExposureTripletDataset(Dataset):
    """One sample per scene. Draw two distinct EVs without replacement."""

    def __init__(self, input_folder, gt_folder, image_prep="resize_256", degradation=True):
        self.image_prep = image_prep
        self.degradation = degradation
        self.degrader = None
        root, targets = Path(input_folder), Path(gt_folder)
        self.scenes = []
        for gt in sorted(targets.rglob("*")):
            if not gt.is_file() or gt.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            folder = root / gt.parent.relative_to(targets)
            paths = []
            for ev in range(-3, 4):
                # Accept both +1 and 1, but never sample them as distinct EVs.
                for name in dict.fromkeys((f"{ev:+d}", str(ev))):
                    path = folder / name / gt.name
                    if path.is_file():
                        paths.append(path)
                        break
            if len(paths) >= 2:
                self.scenes.append((paths, gt))
        if not self.scenes:
            raise ValueError(f"No scenes with two different EVs in {root} and a matching GT in {targets}")

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, index):
        paths, target = self.scenes[index]
        first, second = random.sample(paths, 2)
        images = [read_rgb(p) for p in (first, second, target)]
        if len({x.shape for x in images}) != 1:
            raise ValueError(f"Expected registered, same-size images: {first}, {second}, {target}")
        image_i, image_j, gt = transform_triplet(torch.stack(images), self.image_prep)
        if self.degradation:
            # Keep workers on CPU. The pseudo-GT is never passed into the degrader.
            if self.degrader is None:
                from .RealESRGAN_Deg_Pipeline.Deg_pipeline import Degradation
                self.degrader = Degradation(scale=2, gt_size=480, use_sharp_gt=True, device="cpu")
            _, _, i, _, _, j = self.degrader.forward_interface_contrast(
                image_i[None], image_j[None], same_deg=False)
            image_i, image_j = i[0], j[0]
        return {"image_i": image_i, "image_j": image_j, "gt": gt}
