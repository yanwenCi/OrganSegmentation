import os
import time
import argparse
from typing import Tuple, List

import torch
from torch import nn
from torch.utils.data import DataLoader

from custom_dataloaders import mydataloader, get_train_transforms
from utils import (
    to_tensor,
    bin_dice,
    SegmentationLoss,
)


def build_model(args: argparse.Namespace, device: torch.device) -> nn.Module:
    """
    Build a 3D segmentation model according to args.model_type.

    Currently supports:
        - "monai_unet": 3D UNet from MONAI
    """
    model_type = args.model_type.lower()

    if model_type == "monai_unet":
        try:
            from monai.networks.nets import UNet
        except ImportError:
            raise ImportError(
                "MONAI is not installed. Please install it with "
                "`pip install monai` or `pip install monai[all]`."
            )

        model = UNet(
            spatial_dims=3,
            in_channels=args.in_channels,
            out_channels=args.out_channels,
            channels=(16, 32, 64, 128, 256),
            num_res_units=2,
            strides=(2, 2, 2, 2),
        ).to(device)

    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")

    print("Model architecture:")
    print(model)
    return model


def build_dataloaders(
    args: argparse.Namespace,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build training and validation dataloaders.

    Assumes `mydataloader` returns a torch.utils.data.Dataset.
    """
    # Data augmentation for training set
    train_transforms = get_train_transforms() if args.augmentation else None

    train_dataset = mydataloader(
        data_path=args.img_path,
        phase="train",
        transform=train_transforms,
    )
    valid_dataset = mydataloader(
        data_path=args.img_path,
        phase="valid",
        transform=None,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, valid_loader


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    args: argparse.Namespace,
) -> float:
    """
    Train the model for a single epoch.

    Returns:
        Average training loss over the epoch.
    """
    model.train()
    running_loss = 0.0
    for i_batch, sample_batched in enumerate(train_loader):
        # sample_batched is expected to be (image, label)
        x, y_true = sample_batched['image'], sample_batched['label']
        x = to_tensor(x, device)
        y_true = to_tensor(y_true, device)
        optimizer.zero_grad()
        out = model(x)

        loss = loss_fn(out, y_true)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if (i_batch + 1) % args.print_iters == 0:
            print(f"[Train] Iter {i_batch + 1:4d}, batch loss: {loss.item():.4f}")

        # Optional: early stop iterations per epoch
        if i_batch + 1 >= args.iters_per_epoch:
            break

    avg_loss = running_loss / (i_batch + 1)
    return avg_loss


def validate(
    model: nn.Module,
    valid_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> List[float]:
    """
    Evaluate the model on the validation set using the Dice metric.

    Returns:
        A list of mean Dice scores per class across validation batches.
    """
    model.eval()
    dice_values: List[torch.Tensor] = []

    with torch.no_grad():
        for i_batch, sample_batched in enumerate(valid_loader):
            x, y_true = sample_batched['image'], sample_batched['label']
            x = to_tensor(x, device)
            y_true = to_tensor(y_true, device)

            out = model(x)
            dice_batch = bin_dice(out, y_true)  # tensor of per-class dice
            dice_values.append(dice_batch.cpu())

            if (i_batch + 1) >= args.test_batches:
                break

    dice_stack = torch.stack(dice_values, dim=0)  # (num_batches, num_classes)
    dice_mean =torch.mean(dice_stack, dim=0)
    dice_std = torch.std(dice_stack, dim=0)
    value = dice_mean.tolist()
    std = dice_std.tolist()
    mean_str = [f"{v:.4f}" for v in value]
    std_str  = [f"{v:.4f}" for v in std]
    print(
        f"[Valid] Used batches: {len(dice_values)}, "
        f"Dice per class: {mean_str}, std: {std_str}"
    )

    return value


def trainer(args: argparse.Namespace) -> None:
    """
    Full training loop:
        - build model, optimizer, loss
        - build dataloaders
        - train for N epochs
        - run validation and save best model
    """
    os.makedirs(args.checkpoint, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    # Build model and dataloaders
    model = build_model(args, device)
    train_loader, valid_loader = build_dataloaders(args)

    # Optimizer & loss
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = SegmentationLoss(
        num_classes=args.out_channels,
        dice_loss=True,
        CE_loss=True,
    )

    # Logging
    save_dir = os.path.join(args.checkpoint, args.model_type)
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, "loss_log.txt")
    log_file = open(log_path, "w+")

    best_mean_dice = 0.0
    time_begin = time.time()

    for epoch in range(args.epoch):
        # ---- Training ----
        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            args=args,
        )

        time_elapsed = time.time() - time_begin
        print(
            f"Epoch {epoch + 1}/{args.epoch}, "
            f"Train loss: {train_loss:.4f}, "
            f"Time elapsed: {time_elapsed / 60:.1f} min"
        )

        # ---- Validation ----
        val_dice = validate(
            model=model,
            valid_loader=valid_loader,
            args=args,
            device=device,
        )

        log_file.write(
            f"Epoch {epoch + 1:03d}: "
            f"train_loss={train_loss:.4f}, "
            f"val_dice={val_dice}\n"
        )
        log_file.flush()

        # ---- Save best model ----
        mean_dice = float(sum(val_dice) / len(val_dice))
        if (epoch + 1) % args.save_epoch == 0 and mean_dice > best_mean_dice:
            best_mean_dice = mean_dice
            best_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), best_path)
            print(
                f"  -> New best model saved (mean Dice = {best_mean_dice:.4f}) "
                f"to {best_path}"
            )

    log_file.close()
    print("Training completed.")


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="3D Prostate Segmentation Training Script (MONAI UNet demo)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data & paths
    parser.add_argument("--img_path", type=str, default="./data_interpolated",
                        help="Path to preprocessed images and masks.")
    parser.add_argument("--checkpoint", type=str, default="checkpoint",
                        help="Directory to save checkpoints and logs.")

    # Training hyperparameters
    parser.add_argument("--epoch", type=int, default=100,
                        help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate.")

    # Model configuration
    parser.add_argument("--in_channels", type=int, default=1,
                        help="Number of input image channels.")
    parser.add_argument("--out_channels", type=int, default=9,
                        help="Number of output classes.")
    parser.add_argument(
        "--model_type",
        type=str,
        default="monai_unet",
        choices=["monai_unet"],
        help="Segmentation model type.",
    )

    # Augmentation & loss
    parser.add_argument("--augmentation", action="store_true",
                        help="Enable data augmentation.")
    parser.add_argument("--loss_param", type=int, default=1,
                        help="Reserved loss parameter (unused demo).")

    # Logging & evaluation
    parser.add_argument("--print_iters", type=int, default=50,
                        help="Print training status every N iterations.")
    parser.add_argument("--iters_per_epoch", type=int, default=1000,
                        help="Maximum iterations per epoch.")
    parser.add_argument("--test_batches", type=int, default=100,
                        help="Number of batches to use for validation.")
    parser.add_argument("--save_epoch", type=int, default=5,
                        help="Save best model every N epochs.")

    args = parser.parse_args()

    # Print arguments nicely
    print("========== Training Configuration ==========")
    for k, v in sorted(vars(args).items()):
        print(f"{k:15s} = {v}")
    print("===========================================")

    return args


if __name__ == "__main__":
    args = parse_arguments()
    trainer(args)
