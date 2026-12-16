"""File discovery and loading for training volumes."""

INPUT_SHAPE = (400, 400, 15, 1)
CLASS_NAMES = ("cancer", "control")
NIFTI_SUFFIXES = (".nii", ".nii.gz")


def volume_files(directory, suffixes):
    files = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.name.lower().endswith(suffixes)
    )
    if not files:
        raise ValueError(f"No supported volumes found in {directory}")
    return files


def load_volume(path):
    import numpy as np

    if path.suffix.lower() == ".npy":
        volume = np.load(path, allow_pickle=False)
    else:
        import nibabel as nib

        volume = nib.load(path).get_fdata(dtype=np.float32)

    if volume.shape != INPUT_SHAPE:
        raise ValueError(
            f"{path} has shape {volume.shape}. Expected {INPUT_SHAPE}"
        )
    return volume.astype(np.float32, copy=False)


def load_dataset(cancer_dir, control_dir):
    import numpy as np

    volumes = []
    labels = []
    for label, directory in enumerate((cancer_dir, control_dir)):
        for path in volume_files(directory, NIFTI_SUFFIXES + (".npy",)):
            volumes.append(load_volume(path))
            labels.append(label)

    return np.stack(volumes), np.eye(len(CLASS_NAMES), dtype=np.float32)[labels]
