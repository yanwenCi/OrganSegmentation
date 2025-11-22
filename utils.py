import torch
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, RandFlipd, RandAffined,
    NormalizeIntensityd
)
from monai.data import Dataset, DataLoader
import nibabel as nib
import numpy as np
import torch.nn as nn
import torch.nn.functional as F



def load_nifti_file(file_path):
    """
    Load a NIfTI file and return the data as a numpy array.
    
    Args:
        file_path (str): The path to the NIfTI file.

    Returns:
        numpy.ndarray: The data from the NIfTI file.
    """
    return nib.load(file_path).get_fdata()


def save_nifti_file(data, file_path):
    """
    Save a numpy array as a NIfTI file. 
    
    Args:
        data (numpy.ndarray): The data to save.
        file_path (str): The path to save the NIfTI file.
    """
    nib.save(nib.Nifti1Image(data, np.eye(4)), file_path)   


def to_tensor(x, device):
    x=x.type(torch.FloatTensor).to(device)
    return x

class SegmentationLoss(nn.Module):
    def __init__(self, num_classes, dice_loss=True, CE_loss=True):
        super(SegmentationLoss, self).__init__()
        self.num_classes = num_classes
        self.dice_loss = dice_loss
        self.CE_loss = CE_loss

    def forward(self, y_pred, y_true):
        if self.dice_loss and self.CE_loss:
            dice_loss = func_dice_loss(y_pred, y_true, self.num_classes)
            CE_loss = nn.CrossEntropyLoss()(y_pred, y_true.squeeze(1).long())
            return dice_loss + CE_loss
        elif self.dice_loss:
            return func_dice_loss(y_pred, y_true, self.num_classes)
        elif self.CE_loss:
            return nn.CrossEntropyLoss()(y_pred, y_true.squeeze(1).long())
        else:
            raise ValueError('No loss function selected')

def func_dice_loss(y_pred, y_true, num_classes=9):
    num_classes = y_pred.shape[1] if num_classes is None else num_classes
    if num_classes>1:
         y_pred = torch.softmax(y_pred, dim=1)
         y_true = torch.zeros_like(y_pred).scatter(1, y_true.long(), 1)
    else:
        y_pred = torch.sigmoid(y_pred)
    assert y_pred.shape == y_true.shape, f'prediction shape: {y_pred.shape}, ground truth shape: {y_true.shape}'
  
    # print(y_pred.max(), y_pred.min(), y_true.max(), y_true.min())
    numerator = 2 * torch.sum(y_true * y_pred, dim=(2, 3, 4))
    denominator = torch.sum(y_true, dim=(2, 3, 4)) + torch.sum(y_pred, dim=(2, 3, 4))
    dice = torch.mean((numerator+1e-30) / (denominator+1e-30), dim=1)
   
    return  1-dice.mean()




def bin_dice(y_pred, y_true, logit=True, ifmean=False):
    if logit:
        if y_pred.shape[1]>1:
            y_pred = torch.softmax(y_pred, dim=1)
            y_true = torch.zeros_like(y_pred).scatter(1, y_true.long(), 1)
        else:
            y_pred = torch.sigmoid(y_pred)
    else:
        y_pred = y_pred.type(torch.int64)

    numerator = 2 * torch.sum(y_true * y_pred, axis=[2,3,4])
    denominator = torch.sum(y_true, axis=[2, 3, 4]) + torch.sum(y_pred, axis=[2, 3, 4])
    dice = (numerator+1e-6) / (denominator+1e-6)
    if ifmean:
        return torch.mean(dice)
    else:
        return torch.mean(dice, dim=0)