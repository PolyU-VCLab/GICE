"""GICE training: full adaptive training and SD-Turbo-only finetuning."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from adaptive_composition import gice_losses
from my_utils.training_utils import ExposureTripletDataset, parse_args_paired_training
from pix2pix_turbo import Pix2Pix_Turbo


def build_optimizer(model, args):
    """Fail early if a component is accidentally frozen in full-training mode."""
    frozen = [name for name, param in model.named_parameters() if not param.requires_grad]
    if frozen:
        raise RuntimeError(f"Unexpected frozen parameters: {frozen[:5]}")
    return torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay, eps=args.adam_epsilon,
    )


def main(args):
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers.optimization import get_scheduler
    from tqdm.auto import tqdm

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision, log_with=args.report_to,
        # Schedule once per successful optimizer update, independent of world size.
        step_scheduler_with_optimizer=False,
    )
    set_seed(args.seed)
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    dataset = ExposureTripletDataset(args.input_folder, args.gt_folder, args.train_image_prep,
                                     degradation=not args.no_degradation)
    loader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True,
                        num_workers=args.dataloader_num_workers, pin_memory=torch.cuda.is_available())
    model = Pix2Pix_Turbo(
        pretrained_name=args.pretrained_model_name_or_path, pretrained_path=args.pretrained_path,
        decomp_channels=args.decomp_channels,
        condition_channels=args.condition_channels,
    ).train()
    if args.enable_xformers_memory_efficient_attention:
        model.unet.enable_xformers_memory_efficient_attention()
    if args.gradient_checkpointing:
        model.unet.enable_gradient_checkpointing()

    optimizer = build_optimizer(model, args)
    scheduler = get_scheduler(args.lr_scheduler, optimizer, num_warmup_steps=args.lr_warmup_steps,
                              num_training_steps=args.max_train_steps)
    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
    if args.report_to:
        accelerator.init_trackers(args.tracker_project_name, config=vars(args))
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    accelerator.print(f"{len(dataset)} scenes, {trainable:,}/{total:,} trainable parameters")
    progress = tqdm(total=args.max_train_steps, disable=not accelerator.is_local_main_process)
    step = 0
    optimizer.zero_grad(set_to_none=True)
    while step < args.max_train_steps:
        for batch in loader:
            with accelerator.accumulate(model):
                image_i, image_j = batch["image_i"], batch["image_j"]
                outputs = model(image_i, image_j)
                losses = gice_losses(outputs, image_i, image_j, batch["gt"],
                                     kappa=args.kappa, lambda_smooth=args.lambda_smooth,
                                     lambda_con=args.lambda_con, lambda_enh=args.lambda_enh)
                accelerator.backward(losses["total"])
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if not accelerator.sync_gradients or accelerator.optimizer_step_was_skipped:
                continue
            scheduler.step()
            step += 1
            progress.update()
            if step == 1 or step % 10 == 0 or step == args.max_train_steps:
                metrics = {name: value.detach().item() for name, value in losses.items()}
                metrics["lr"] = scheduler.get_last_lr()[0]
                progress.set_postfix(metrics)
                if args.report_to:
                    accelerator.log(metrics, step=step)
            if step % args.checkpointing_steps == 0 or step == args.max_train_steps:
                if accelerator.is_main_process:
                    out = Path(args.output_dir) / "checkpoints" / "latest.pkl"
                    accelerator.unwrap_model(model).save_model(out)
                accelerator.wait_for_everyone()
            if step >= args.max_train_steps:
                break
    progress.close()
    accelerator.end_training()


# ---------------------------------------------------------------------------
# SD-Turbo-only finetuning
# ---------------------------------------------------------------------------

# The exposure-aware branch: kept fixed during finetuning (weights loaded from
# the checkpoint but never updated). Everything else is the SD-Turbo backbone.
DECOMP_MODULES = ("decomposition", "encoder_e", "encoder_c", "injections")


def freeze_exposure_decomposition(model):
    """Freeze E/C decomposition, condition encoders and adaptive injections."""
    frozen_params = 0
    for name in DECOMP_MODULES:
        for param in getattr(model, name).parameters():
            param.requires_grad_(False)
            frozen_params += param.numel()
    return frozen_params


def sd_turbo_parameters(model):
    """Trainable SD-Turbo parameters: VAE, UNet, VAE skips and the prompt."""
    params = list(model.vae.parameters())
    params += list(model.unet.parameters())
    params += list(model.skips.parameters())
    params.append(model.learnable_prompt)
    return params


def main_finetune(args):
    """Finetune SD-Turbo only, with L2 + LPIPS; exposure decomposition frozen."""
    import lpips
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers.optimization import get_scheduler
    from tqdm.auto import tqdm

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision, log_with=args.report_to,
        step_scheduler_with_optimizer=False,
    )
    set_seed(args.seed)
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    dataset = ExposureTripletDataset(args.input_folder, args.gt_folder, args.train_image_prep,
                                     degradation=not args.no_degradation)
    loader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True,
                        num_workers=args.dataloader_num_workers, pin_memory=torch.cuda.is_available())
    model = Pix2Pix_Turbo(
        pretrained_name=args.pretrained_model_name_or_path, pretrained_path=args.pretrained_path,
        decomp_channels=args.decomp_channels, condition_channels=args.condition_channels,
    ).train()
    if args.enable_xformers_memory_efficient_attention:
        model.unet.enable_xformers_memory_efficient_attention()
    if args.gradient_checkpointing:
        model.unet.enable_gradient_checkpointing()

    # Sanity checks: exposure-aware branch frozen, optimizer sees only SD-Turbo.
    n_frozen = freeze_exposure_decomposition(model)
    params_to_opt = sd_turbo_parameters(model)
    if not all(p.requires_grad for p in params_to_opt):
        raise RuntimeError("The optimizer received a frozen SD-Turbo parameter")
    for name in DECOMP_MODULES:
        if any(p.requires_grad for p in getattr(model, name).parameters()):
            raise RuntimeError(f"{name} was not frozen")

    optimizer = torch.optim.AdamW(
        params_to_opt, lr=args.learning_rate, betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay, eps=args.adam_epsilon,
    )
    scheduler = get_scheduler(args.lr_scheduler, optimizer, num_warmup_steps=args.lr_warmup_steps,
                              num_training_steps=args.max_train_steps)

    # LPIPS is a fixed perceptual metric: fp32, eval, no gradients, not prepared.
    net_lpips = lpips.LPIPS(net="vgg").to(accelerator.device).eval()
    net_lpips.requires_grad_(False)

    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
    if args.report_to:
        accelerator.init_trackers(args.tracker_project_name, config=vars(args))

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    accelerator.print(
        f"[ft] {len(dataset)} scenes, {trainable:,}/{total:,} trainable "
        f"(SD-Turbo only; {n_frozen:,} exposure-decomposition params frozen)")
    accelerator.print(f"[ft] loss = L2 + {args.lambda_lpips} * LPIPS")

    progress = tqdm(total=args.max_train_steps, disable=not accelerator.is_local_main_process)
    step = 0
    optimizer.zero_grad(set_to_none=True)
    while step < args.max_train_steps:
        for batch in loader:
            with accelerator.accumulate(model):
                image_i, target = batch["image_i"], batch["gt"]
                # image_j is unused: with the decomposition branch frozen, a
                # degraded image and its pseudo-GT suffice for this stage.
                enhanced = model(image_i)
                loss_l2 = torch.mean((enhanced.float() - target.float()) ** 2)
                with torch.no_grad():
                    loss_lpips = net_lpips(enhanced.float(), target.float()).mean()
                loss = loss_l2 + args.lambda_lpips * loss_lpips

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(params_to_opt, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if not accelerator.sync_gradients or accelerator.optimizer_step_was_skipped:
                continue
            scheduler.step()
            step += 1
            progress.update()
            if step == 1 or step % 10 == 0 or step == args.max_train_steps:
                metrics = {"loss_l2": loss_l2.detach().item(),
                           "loss_lpips": loss_lpips.item(),
                           "total": loss.detach().item(),
                           "lr": scheduler.get_last_lr()[0]}
                progress.set_postfix(metrics)
                if args.report_to:
                    accelerator.log(metrics, step=step)
            if step % args.checkpointing_steps == 0 or step == args.max_train_steps:
                if accelerator.is_main_process:
                    out = Path(args.output_dir) / "checkpoints" / "latest.pkl"
                    accelerator.unwrap_model(model).save_model(out)
                accelerator.wait_for_everyone()
            if step >= args.max_train_steps:
                break
    progress.close()
    accelerator.end_training()


if __name__ == "__main__":
    main(parse_args_paired_training())
