import nibabel as nib
import numpy as np
import os

def interpolate_volume(input_volume, target_shape, ismask=False):
    """
    Interpolates the input 3D volume to the target shape using trilinear interpolation.

    Parameters:
    input_volume (numpy.ndarray): The input 3D volume to be interpolated.
    target_shape (tuple): The desired output shape (depth, height, width).

    Returns:
    numpy.ndarray: The interpolated 3D volume.
    """
    from scipy.ndimage import zoom

    # Calculate the zoom factors for each dimension
    zoom_factors = [t / s for t, s in zip(target_shape, input_volume.shape)]
    order = 0 if ismask else 1
    # Perform the interpolation
    interpolated_volume = zoom(input_volume, zoom_factors, order=order, mode='nearest')  # order=1 for trilinear interpolation
    interpolated_volume = _crop_or_pad_to_shape(interpolated_volume, target_shape, is_mask=ismask)
    return interpolated_volume

def _crop_or_pad_to_shape(x, target_shape, is_mask=False):
    out = x
    # crop
    slices = []
    for d, t in zip(out.shape, target_shape):
        if d > t:
            start = (d - t) // 2
            slices.append(slice(start, start + t))
        else:
            slices.append(slice(0, d))
    out = out[tuple(slices)]
    # pad
    pad_width = []
    for d, t in zip(out.shape, target_shape):
        if d < t:
            total = t - d
            pad_width.append((total // 2, total - total // 2))
        else:
            pad_width.append((0, 0))
    if any(p != (0, 0) for p in pad_width):
        mode = 'edge' if is_mask else 'edge'
        out = np.pad(out, pad_width, mode=mode)
    return out

def load_nifti_file(file_path):
    """
    Loads a NIfTI file and returns the image data as a numpy array.

    Parameters:
    file_path (str): The path to the NIfTI file.

    Returns:
    numpy.ndarray: The image data from the NIfTI file.
    """
    nifti_img = nib.load(file_path)
    print(nifti_img.header.get_zooms(), nifti_img.shape)
    return nifti_img.get_fdata()    

def save_nifti_file(data, reference_file_path, output_file_path):
    """
    Saves a numpy array as a NIfTI file using a reference file for affine and header.

    Parameters:
    data (numpy.ndarray): The image data to be saved.
    reference_file_path (str): The path to the reference NIfTI file.
    output_file_path (str): The path where the output NIfTI file will be saved.
    """
    reference_img = nib.load(reference_file_path)
    new_img = nib.Nifti1Image(data, affine=reference_img.affine, header=reference_img.header)
    nib.save(new_img, output_file_path)

if __name__ == "__main__":
    # Example usage
    files = os.listdir('./data')
    files  = [f for f in files if 'img' in f]
    for i, file in enumerate(files):
        print(f'Processing file {i+1}/{len(files)}: {file}')
        if file.endswith('.nii') or file.endswith('.nii.gz'):
            input_path = os.path.join('./data', file)
            output_path = os.path.join('./data_interpolated', file)
            mask_path = input_path.replace('img', 'mask')
            output_mask_path = output_path.replace('img', 'mask')
            # Load the NIfTI file
            volume = load_nifti_file(input_path)
            mask = load_nifti_file(mask_path)
            # Define the target shape (example: 128x128x128)
            target_shape = (192, 192, 48)
            
            # Interpolate the volume
            interpolated_volume = interpolate_volume(volume, target_shape)
            interpolated_mask = interpolate_volume(mask, target_shape, ismask=True)
            
            # Save the interpolated volume
            save_nifti_file(interpolated_volume, input_path, output_path)
            save_nifti_file(np.array(interpolated_mask.round(), dtype=np.int32), mask_path, output_mask_path)