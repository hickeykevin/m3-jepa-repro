import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import lightning.pytorch as pl
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

def radtext_clean(text: str) -> str:
    # Placeholder for simple cleaning
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_findings_and_impression(report_text: str) -> Tuple[str, str]:
    findings = ""
    impression = ""
    # Simple regex extraction often works for MIMIC
    findings_match = re.search(r"FINDINGS:\s*(.*?)(?:\n[A-Z ]+:|\Z)", report_text, re.DOTALL | re.IGNORECASE)
    impression_match = re.search(r"IMPRESSION:\s*(.*?)(?:\n[A-Z ]+:|\Z)", report_text, re.DOTALL | re.IGNORECASE)
    
    if findings_match:
        findings = findings_match.group(1).strip()
    if impression_match:
        impression = impression_match.group(1).strip()
    
    return radtext_clean(findings), radtext_clean(impression)

def get_best_caption(findings: str, impression: str) -> str:
    """Selects findings if substantial, otherwise impression."""
    if len(findings.split()) >= 5:
        return findings
    if impression:
        return impression
    return findings # fallback

# ==========================================
# 1. DATASET
# ==========================================

class MimicCxrDataset2(Dataset):
    def __init__(self, df, reports_root, images_root, transform=None, tokenizer=None):
        self.df = df.reset_index(drop=True)
        self.reports_root = Path(reports_root)
        self.images_root = Path(images_root)
        self.transform = transform
        self.tokenizer = tokenizer
        
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        subject_id = str(row["subject_id"])
        study_id = str(row["study_id"])
        dicom_id = str(row["dicom_id"])

        # Load Text
        report_path = self.reports_root / "files" / f"p{subject_id[:2]}" / f"p{subject_id}" / f"s{study_id}.txt"
        findings = ""
        impression = ""
        text = ""
        
        if report_path.exists():
            with open(report_path, "r", errors="ignore") as f:
                content = f.read()
                findings, impression = extract_findings_and_impression(content)
                text = f"{findings} {impression}".strip()
        
        # Load Image
        base_dir = self.images_root / "files" / f"p{subject_id[:2]}" / f"p{subject_id}" / f"s{study_id}"
        image_path = None
        candidates = [f"{dicom_id}.jpg", f"{dicom_id}.png", f"{dicom_id}.dcm"]
        if base_dir.exists():
            for c in candidates:
                if (base_dir / c).exists():
                    image_path = base_dir / c
                    break
        
        if image_path:
            try:
                img = Image.open(image_path).convert("RGB")
            except:
                img = Image.new("RGB", (512, 512))
        else:
            img = Image.new("RGB", (512, 512))

        if self.transform:
            img = self.transform(img)
            
        caption = get_best_caption(findings, impression)
        if not caption:
             caption = text # absolute fallback
             
        return {
            "image": img,
            "caption": caption,
            "findings": findings, 
            "impression": impression,
            "study_id": study_id
        }

class MimicDataModule2(pl.LightningDataModule):
    def __init__(
        self, 
        metadata_csv: str, 
        reports_root: str, 
        images_root: str, 
        img_size: int = 504, 
        patch_size: int = 14,
        batch_size: int = 32, 
        num_workers: int = 4,
        **kwargs
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})!")

        self.metadata_csv = metadata_csv
        self.reports_root = reports_root
        self.images_root = images_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.img_size = img_size
        
        self.transform = transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def setup(self, stage=None):
        df = pd.read_csv(self.metadata_csv)
        unique_subjects = df["subject_id"].unique()
        np.random.shuffle(unique_subjects)
        
        split_idx = int(len(unique_subjects) * 0.9)
        train_subjects = unique_subjects[:split_idx]
        val_subjects = unique_subjects[split_idx:]
        
        train_df = df[df["subject_id"].isin(train_subjects)].reset_index(drop=True)
        val_df = df[df["subject_id"].isin(val_subjects)].reset_index(drop=True)
        
        self.train_ds = MimicCxrDataset2(train_df, self.reports_root, self.images_root, transform=self.transform)
        self.val_ds = MimicCxrDataset2(val_df, self.reports_root, self.images_root, transform=self.transform)

    def train_dataloader(self):
        # Note: PyTorch Lightning automatically adds DistributedSampler in DDP mode
        # which ensures all ranks get the same number of batches, preventing all_gather deadlocks
        return DataLoader(
            self.train_ds, 
            batch_size=self.batch_size, 
            shuffle=True,  # Lightning will set shuffle=False when using DistributedSampler
            num_workers=self.num_workers, 
            drop_last=True,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_ds, 
            batch_size=self.batch_size, 
            num_workers=self.num_workers, 
            drop_last=True,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )