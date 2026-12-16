"""Resize one cohort of NIfTI volumes for model training."""

import argparse
from pathlib import Path

from .data import INPUT_SHAPE, NIFTI_SUFFIXES, volume_files


def preprocess_directory(input_dir, output_dir):
    import nibabel as nib
    import numpy as np
    from skimage.transform import resize

    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Use different input and output directories")

    files = volume_files(input_dir, NIFTI_SUFFIXES)
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in files:
        volume = nib.load(path).get_fdata(dtype=np.float32)
        resized = resize(volume, INPUT_SHAPE)
        name = path.name[:-7] if path.name.lower().endswith(".nii.gz") else path.stem
        image = nib.Nifti1Image(resized, np.eye(4))
        nib.save(image, output_dir / f"{name}_processed.nii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    preprocess_directory(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
