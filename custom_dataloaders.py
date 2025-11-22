"""
Simple NIfTI dataset demo for 3D image segmentation with MONAI transforms.

- Reads image / mask pairs from a folder.
- Splits data into train / valid / test by simple index split.
- Applies MONAI dictionary-style transforms (same random transform for image & label).
"""

import os
from typing import Optional, Dict, Any, List

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    RandFlipd,
    RandAffined,
    NormalizeIntensityd,
)


def load_nifti_file(path: str, add_channel_axis: bool = True) -> np.ndarray:
    """
    Load a NIfTI file and return the data as a NumPy array.

    Args:
        path: Path to the NIfTI file.
        add_channel_axis: If True, add a leading channel dimension (C, D, H, W).

    Returns:
        3D or 4D NumPy array.
    """
    data = nib.load(path).get_fdata().astype(np.float32)
    if add_channel_axis:
        # (D, H, W) -> (1, D, H, W)
        data = np.expand_dims(data, axis=0)
    return data


def save_nifti_file(data: np.ndarray, path: str) -> None:
    """
    Save a NumPy array as a NIfTI file.

    Args:
        data: Numpy array with shape (D, H, W) or (C, D, H, W).
        path: Output file path.
    """
    # If channel-first, take first channel for saving.
    if data.ndim == 4:
        data_to_save = data[0]
    else:
        data_to_save = data

    nii = nib.Nifti1Image(data_to_save, affine=np.eye(4))
    nib.save(nii, path)


def get_train_transforms() -> Compose:
    """
    Build MONAI dictionary-style transforms for training.

    These transforms expect a dict with keys "image" and "label",
    each mapped to a torch.Tensor or NumPy array (C, D, H, W).
    """
    train_transforms = Compose([
        # We already load with channel-first, but this is harmless and explicit
        # EnsureChannelFirstd(keys=["image", "label"]),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandAffined(
            keys=["image", "label"],
            prob=0.5,
            rotate_range=(0.1, 0.1, 0.1),
            translate_range=(5, 5, 5),
            mode=("bilinear", "nearest"),  # image, label
        ),
    ])
    return train_transforms


class mydataloader(Dataset):
    """
    Simple NIfTI dataset for 3D image segmentation.

    Folder structure assumption:
        data_path/
            patient_001_img.nii
            patient_001_mask.nii
            patient_002_img.nii
            patient_002_mask.nii
            ...

    We select all files that contain 'img.nii' as image files, and
    assume the corresponding mask uses the same name with 'mask.nii'.
    """

    def __init__(
        self,
        data_path: str,
        phase: str = "train",
        transform: Optional[Compose] = None,
        train_ratio: float = 0.8,
        valid_ratio: float = 0.1,
    ) -> None:
        """
        Args:
            data_path: Folder containing the NIfTI files.
            phase: One of {"train", "valid", "test"}.
            transform: MONAI Compose of dictionary transforms, or None.
            train_ratio: Fraction of data used for training.
            valid_ratio: Fraction of data used for validation.
        """
        super().__init__()
        self.data_path = data_path
        self.phase = phase
        self.transform = transform

        # Collect all image files
        all_files = sorted(f for f in os.listdir(data_path) if "img.nii" in f)
        n_total = len(all_files)
        n_train = int(n_total * train_ratio)
        n_valid = int(n_total * valid_ratio)

        if phase == "train":
            self.image_files = all_files[:n_train]
        elif phase == "valid":
            self.image_files = all_files[n_train:n_train + n_valid]
        else:  # "test"
            self.image_files = all_files[n_train + n_valid:]

        print(
            f"[{phase}] Found {len(self.image_files)} image files "
            f"out of {n_total} in '{data_path}'"
        )

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Any:
        """
        Load image & mask, apply optional transforms, and return tensors.

        Returns:
            image: torch.Tensor, shape (C, D, H, W), float32
            label: torch.Tensor, shape (1, D, H, W), int64 (class indices 0..8)
        """
        img_name = self.image_files[idx]
        img_path = os.path.join(self.data_path, img_name)

        # Derive mask file path from image file name
        mask_name = img_name.replace("img.nii", "mask.nii")
        mask_path = os.path.join(self.data_path, mask_name)

        # Load as NumPy (C, D, H, W)
        image_np = load_nifti_file(img_path, add_channel_axis=True)
        mask_np = load_nifti_file(mask_path, add_channel_axis=True)

        # Convert to tensors
        image = torch.from_numpy(image_np)          # float32
        label = torch.from_numpy(mask_np).long()    # here we treat mask as class indices

        sample: Dict[str, torch.Tensor] = {
            "image": image,
            "label": label,
        }

        # Apply MONAI transforms (if any)
        if self.transform is not None:
            sample = self.transform(sample)

        return sample
       