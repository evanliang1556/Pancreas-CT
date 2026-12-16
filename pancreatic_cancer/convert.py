"""Convert one cohort of DICOM series to NIfTI."""

import argparse
from pathlib import Path


def convert_directory(input_dir, output_dir):
    import dicom2nifti

    series = sorted(path for path in input_dir.iterdir() if path.is_dir())
    if not series:
        raise ValueError(f"No DICOM series directories found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for index, directory in enumerate(series, start=1):
        destination = output_dir / f"pancreas_{index}.nii.gz"
        dicom2nifti.dicom_series_to_nifti(str(directory), str(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    convert_directory(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
