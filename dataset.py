
import os
from pathlib import Path
from typing import Iterator, Tuple, Optional
from dataclasses import dataclass

import numpy as np
from PIL import Image


# Base data directory - update this path to your local data location
DATA_ROOT = Path("../medsam_data")

# Text prompts for each dataset
DATASET_PROMPTS = {
    "CT_MRI_DATA": "Liver"
}


@dataclass
class Sample:
    """A single dataset sample."""
    image: np.ndarray          # RGB image (H, W, 3)
    gt_mask: np.ndarray        # Binary mask (H, W)
    dataset_name: str
    sample_id: str
    text_prompt: str

def load_ct_mri(max_samples: Optional[int] = None) -> Iterator[Sample]:
    """
    Load ETIS-Larib dataset.

    Structure:
        ETIS-Larib/
        ├── images/N.png   # Original image
        └── labels/N.png    # Mask
    """
    dataset_dir = Path("/home/data4/zy/data/CT_MRI_DATA")
    image_dir = dataset_dir / "images" / "Delay" / "pngs"
    mask_dir = dataset_dir / "labels" / "Delay" / "pngs"

    # Find all images
    image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.png')],
                         key=lambda x: str(x.replace('.png', '')))

    if max_samples:
        image_files = image_files[:max_samples]

    for img_file in image_files:
        sample_id = img_file.replace('.png', '')

        # Load image
        img_path = image_dir / img_file
        image = np.array(Image.open(img_path).convert('RGB')) # ndarray(1024,1024,3)

        # Load ground truth
        mask_path = mask_dir / img_file

        if not mask_path.exists():
            continue

        gt_mask = np.array(Image.open(mask_path).convert('L'))
        gt_mask = (gt_mask > 127).astype(np.uint8)  # Binarize

        yield Sample(
            image=image,
            gt_mask=gt_mask,
            dataset_name="CT_MRI_DATA",
            sample_id=sample_id,
            text_prompt=DATASET_PROMPTS["CT_MRI_DATA"]
        )

DATASET_LOADERS = {
    "CT_MRI_DATA": load_ct_mri
}

def load_dataset(dataset_name: str, max_samples: Optional[int] = None) -> Iterator[Sample]:
    """Load a dataset by name."""
    if dataset_name not in DATASET_LOADERS:
        raise ValueError(f"Unknown dataset: {dataset_name}. "
                         f"Available: {list(DATASET_LOADERS.keys())}")
    return DATASET_LOADERS[dataset_name](max_samples)


def load_all_datasets(max_samples_per_dataset: Optional[int] = None) -> Iterator[Sample]:
    """Load all datasets."""
    for dataset_name in DATASET_LOADERS:
        yield from load_dataset(dataset_name, max_samples_per_dataset)


def get_dataset_info() -> dict:
    """Get information about available datasets."""
    info = {}
    for name, loader in DATASET_LOADERS.items():
        samples = list(loader())
        info[name] = {
            "num_samples": len(samples),
            "text_prompt": DATASET_PROMPTS[name],
        }
        if samples:
            info[name]["image_shape"] = samples[0].image.shape
    return info


if __name__ == "__main__":
    # Test loading
    print("Testing dataset loaders...")
    print("=" * 60)

    samples = list(load_ct_mri(max_samples=2))
    print(f"  Loaded {len(samples)} samples")
    if samples:
        s=samples[0]
        print(f"  Image shape: {s.image.shape}")
        print(f"  Mask shape: {s.gt_mask.shape}")
        print(f"  Mask unique values: {np.unique(s.gt_mask)}")
        print(f"  Text prompt: {s.text_prompt}")

    print("\n" + "=" * 60)
    print("Dataset loading test complete!")