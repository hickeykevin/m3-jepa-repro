import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import lightning.pytorch as pl
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from src.models.m3_jepa.vision_handlers import VisionModelFactory

# Try to import kaggle, but don't fail immediately if not present
try:
    import kaggle
except ImportError:
    kaggle = None

from src.utils import RankedLogger
log = RankedLogger(__name__, rank_zero_only=True)


class CheXpertDataset(Dataset):
    """
    Dataset for CheXpert.
    Assumes the data is structured as downloaded from Kaggle (ashery/chexpert).
    """

    def __init__(
        self,
        csv_file: Union[str, Path],
        root_dir: Union[str, Path],
        image_encoder_name: str,
        image_mode: str = "L",
        transforms: Optional[Callable] = None,
    ):
        self.df = pd.read_csv(csv_file)
        self.root_dir = Path(root_dir)
        self.image_mode = image_mode
        self.image_encoder_name = image_encoder_name
        self.transforms = transforms

        self.vision_model = VisionModelFactory.create_handler(model_name=image_encoder_name)
        self.vision_model.load_preprocessor(model_name=image_encoder_name, return_preprocessor=False)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str, int]]:
        row = self.df.iloc[idx]
        
        # Path adjustment: The CSV usually contains "CheXpert-v1.0-small/train/patient.../view.jpg"
        # We need to strip the "CheXpert-v1.0-small/" prefix to match the local structure
        # where data is in data/chexpert/{train,valid}
        csv_path = str(row["Path"])
        if csv_path.startswith("CheXpert-v1.0-small/"):
            relative_path = csv_path.replace("CheXpert-v1.0-small/", "", 1)
        else:
            relative_path = csv_path
            
        img_path = self.root_dir / relative_path
        
        if not img_path.exists():
            # Fallback or error? For now, raise error to be safe.
            raise FileNotFoundError(f"Image not found: {img_path}")

        image = Image.open(img_path)
        if self.image_mode == "L":
            image = image.convert("L")
        elif self.image_mode == "RGB":
            image = image.convert("RGB")

        # Apply augmentation if provided (e.g. for training split)
        if self.transforms:
            image = self.transforms(image)

        img_tensor = self.vision_model.process_image(image)

        # Labels: CheXpert has multiple labels. 
        # For this basic setup, we'll just return the image and the path/metadata.
        # If specific labels are needed (e.g. for classification), they should be extracted here.
        # Common labels: No Finding, Enlarged Cardiomediastinum, Cardiomegaly, Lung Opacity, etc.
        # We'll return the whole row as a dict for flexibility for now, or just specific ones.
        
        sample = {
            "images": img_tensor,
            "path": str(relative_path),
            "patient_id": str(relative_path).split("/")[1], # Extract patient ID from path (e.g. train/patient12345/...) -> patient12345
        }
        
        # Add labels if present in columns
        labels = [
            "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", 
            "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis", 
            "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"
        ]
        self.labels = labels
        
        label_tensor = []
        for label in labels:
            if label in row:
                # CheXpert labels: 1.0 (positive), 0.0 (negative), -1.0 (uncertain), NaN (missing)
                val = row[label]
                if pd.isna(val):
                    val = 0.0 # Treat missing as negative? Or handle differently.
                elif val == -1.0:
                    val = 1.0 # Treat uncertain as positive? (U-Ones policy) or 0.0 (U-Zeros)
                label_tensor.append(float(val))
        
        if label_tensor:
            sample["labels"] = torch.tensor(label_tensor, dtype=torch.float32)

        return sample


class CheXpertDataModule(pl.LightningDataModule):
    def __init__(
        self,
        image_encoder_name: str,
        data_dir: str = "data/chexpert",
        batch_size: int = 32,
        num_workers: int = 4,
        image_mode: str = "L",
        train_frac: float = 0.8,
        train_transforms: Optional[Callable] = None,
    ):
        super().__init__()
        self.image_encoder_name = image_encoder_name
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_mode = image_mode
        self.train_frac = train_frac
        self.train_transforms = train_transforms
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def prepare_data(self):
        """
        Download the dataset if it doesn't exist.
        """
        # Check for train.csv and valid.csv directly in data_dir
        if (self.data_dir / "train.csv").exists() and (self.data_dir / "valid.csv").exists():
            print(f"CheXpert dataset found at {self.data_dir}")
            return

        print(f"CheXpert dataset not found at {self.data_dir}. Attempting to download...")
        
        if kaggle is None:
            raise ImportError(
                "The 'kaggle' library is not installed. Please install it with `pip install kaggle` "
                "and ensure you have your ~/.kaggle/kaggle.json credentials set up."
            )

        # Authenticate
        try:
            kaggle.api.authenticate()
        except Exception as e:
            raise RuntimeError(
                "Failed to authenticate with Kaggle. Please ensure ~/.kaggle/kaggle.json exists."
            ) from e

        # Download
        self.data_dir.mkdir(parents=True, exist_ok=True)
        try:
            kaggle.api.dataset_download_files(
                "ashery/chexpert",
                path=self.data_dir,
                unzip=True
            )
            print("Download and extraction complete.")
        except Exception as e:
            raise RuntimeError("Failed to download dataset from Kaggle.") from e

    def setup(self, stage: Optional[str] = None):
        # The dataset is expected to be in data_dir with train.csv and valid.csv
        train_csv_path = self.data_dir / "train.csv"
        valid_csv_path = self.data_dir / "valid.csv"
        
        if not train_csv_path.exists():
             raise FileNotFoundError(f"Could not find train.csv at {train_csv_path}")

        # Load full train set
        full_train_df = pd.read_csv(train_csv_path)
        
        # Splitting by patient ID to avoid leakage
        # Path format in CSV: CheXpert-v1.0-small/train/patientXXXXX/...
        # We need to extract patient ID.
        def get_patient_id(path):
            parts = path.split("/")
            # Standard: CheXpert-v1.0-small/train/patientXXXXX/studyY/...
            # We want 'patientXXXXX'
            for part in parts:
                if part.startswith("patient"):
                    return part
            return "unknown"

        unique_patients = full_train_df["Path"].apply(get_patient_id).unique()
        log.info(f"Found {len(unique_patients)} unique patients in training CSV.")
        if "unknown" in unique_patients and len(unique_patients) < 10:
             log.warning("WARNING: Wide use of 'unknown' patient ID. Split may be leaking!")
        
        # Deterministic split (seed handled externally if needed, but here we just need consistency)
        # We'll use a fixed seed for the split to ensure consistency across runs even if global seed changes,
        # or rely on the user's global seed if they set it before calling setup.
        # The user said "we don't need to worry about setting random seeds, i do that in my src/train.py script".
        # However, for dataset splitting, we often want it to be deterministic regardless of training seed.
        # But I will follow instructions and remove explicit seed argument.
        # I'll use a local generator or just numpy with whatever state it has, or maybe a fixed state just for this split?
        # "we don't need to worry about setting random seeds" implies I shouldn't take a seed arg.
        # I will assume the global seed set in train.py is sufficient for numpy.random.shuffle here.
        
        import numpy as np
        # np.random.seed(self.seed) # Removed as requested
        np.random.shuffle(unique_patients)
        
        n_train = int(len(unique_patients) * self.train_frac)
        train_patients = set(unique_patients[:n_train])
        val_patients = set(unique_patients[n_train:])
        
        train_df = full_train_df[full_train_df["Path"].apply(get_patient_id).isin(train_patients)].reset_index(drop=True)
        val_df = full_train_df[full_train_df["Path"].apply(get_patient_id).isin(val_patients)].reset_index(drop=True)
        
        self.train_dataset = CheXpertDataset(
            csv_file=train_csv_path, 
            root_dir=self.data_dir,
            image_encoder_name=self.image_encoder_name,
            image_mode=self.image_mode,
            transforms=self.train_transforms
        )
        # Monkey patch the df
        self.train_dataset.df = train_df
        
        self.val_dataset = CheXpertDataset(
            csv_file=train_csv_path,
            root_dir=self.data_dir,
            image_encoder_name=self.image_encoder_name,
            image_mode=self.image_mode
        )
        self.val_dataset.df = val_df
        
        # Official validation set as test set
        self.test_dataset = CheXpertDataset(
            csv_file=valid_csv_path,
            root_dir=self.data_dir,
            image_encoder_name=self.image_encoder_name,
            image_mode=self.image_mode
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
