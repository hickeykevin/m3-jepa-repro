import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


from src.models.m3_jepa.vision_handlers import VisionModelFactory


def extract_findings_or_impression(report_text: str) -> str:
    """
    Extracts the FINDINGS section if present and not empty/short, otherwise the IMPRESSION section.
    """
    findings = ""
    impression = ""
    # Use regex to find sections (case-insensitive, multiline)
    findings_match = re.search(
        r"FINDINGS:\s*(.*?)(?:\n[A-Z ]+:|\Z)", report_text, re.DOTALL | re.IGNORECASE
    )
    impression_match = re.search(
        r"IMPRESSION:\s*(.*?)(?:\n[A-Z ]+:|\Z)", report_text, re.DOTALL | re.IGNORECASE
    )
    if findings_match:
        findings = findings_match.group(1).strip()
    if impression_match:
        impression = impression_match.group(1).strip()
    # Use findings if present and at least 5 words, else impression
    if findings and len(findings.split()) >= 5:
        return findings
    elif impression:
        return impression
    else:
        return report_text.strip()  # fallback: return whole report


def clean_caption_text(text: str) -> str:
    """
    Cleans up caption text by removing newlines and excessive whitespace.
    """
    # Replace newlines and carriage returns with a space
    text = text.replace("\n", " ").replace("\r", " ")
    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text)
    # Strip leading/trailing whitespace
    return text.strip()





def _build_report_path(
    reports_root: Union[str, Path],
    subject_id: Union[str, int],
    study_id: Union[str, int],
) -> Path:
    """
    Construct the expected report path following the MIMIC-CXR layout:
      reports_root/files/p{subject_id[:2]}/p{subject_id}/s{study_id}.txt
    """
    subject_id = str(subject_id)
    study_id = str(study_id)
    p_folder = f"p{subject_id[:2]}"
    subject_folder = f"p{subject_id}"
    report_filename = f"s{study_id}.txt"
    return Path(reports_root) / "files" / p_folder / subject_folder / report_filename


def _study_dir(
    images_root: Union[str, Path],
    subject_id: Union[str, int],
    study_id: Union[str, int],
) -> Path:
    subject_id = str(subject_id)
    study_id = str(study_id)
    p_folder = f"p{subject_id[:2]}"
    subject_folder = f"p{subject_id}"
    return Path(images_root) / "files" / p_folder / subject_folder / f"s{study_id}"


def _candidate_image_paths(
    images_root: Union[str, Path],
    subject_id: Union[str, int],
    study_id: Union[str, int],
    dicom_id: str,
    prefer_exts: Sequence[str],
) -> List[Path]:
    """
    Generate candidate paths where an image might live, given a root that mirrors the original MIMIC-CXR structure.
    We try multiple filename conventions and extensions, favoring those in prefer_exts order.
    """
    candidates: List[Path] = []
    base_dir = _study_dir(images_root, subject_id, study_id)

    # 1) Most likely: s{study_id}/{dicom_id}.{ext}
    for ext in prefer_exts:
        candidates.append(base_dir / f"{dicom_id}{ext}")

    # 2) Some exports might put just one image per study with the study id or a simplified name.
    # Try common fallbacks:
    for ext in prefer_exts:
        candidates.append(base_dir / f"s{study_id}{ext}")
        candidates.append(base_dir / f"{study_id}{ext}")

    # 3) Sometimes the dicom id may have uppercase/other variations. Try lowercased.
    did_lower = dicom_id.lower()
    if did_lower != dicom_id:
        for ext in prefer_exts:
            candidates.append(base_dir / f"{did_lower}{ext}")

    return candidates


def _find_image_path_with_fallback(
    images_root: Union[str, Path],
    subject_id: Union[str, int],
    study_id: Union[str, int],
    dicom_id: str,
    prefer_exts: Sequence[str],
    fallback_to_any_image_in_study: bool = True,
) -> Optional[Path]:
    """
    Try to resolve the image path by checking multiple candidate filenames and extensions.
    If not found and fallback is enabled, return the first file in the study directory with a preferred extension.
    """
    # Try direct candidates
    for p in _candidate_image_paths(
        images_root, subject_id, study_id, dicom_id, prefer_exts
    ):
        if p.exists():
            return p

    # Fallback: scan the study directory and pick the first matching extension
    if fallback_to_any_image_in_study:
        stdir = _study_dir(images_root, subject_id, study_id)
        if stdir.exists() and stdir.is_dir():
            try:
                files = sorted([stdir / f for f in os.listdir(stdir)])
                for ext in prefer_exts:
                    for f in files:
                        if f.is_file() and f.suffix.lower() == ext:
                            return f
            except Exception:
                # If listing fails for any reason, just return None
                return None

    return None


def _load_dicom_as_pil(path: Union[str, Path]) -> Image.Image:
    """
    Load a DICOM file and convert to a PIL image (mode 'L').
    Requires pydicom to be installed.
    """
    try:
        import pydicom  # type: ignore
    except Exception as e:
        raise ImportError(
            "Loading DICOM images requires the 'pydicom' package. Install with: pip install pydicom"
        ) from e

    ds = pydicom.dcmread(str(path))
    # Convert to numpy array
    pixel = ds.pixel_array.astype(np.float32)

    # Apply rescale slope/intercept if present
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    pixel = pixel * slope + intercept

    # Normalize to 0-255
    minv = np.min(pixel)
    maxv = np.max(pixel)
    if maxv > minv:
        pixel = (pixel - minv) / (maxv - minv)
    else:
        pixel = np.zeros_like(pixel)
    pixel = (pixel * 255.0).clip(0, 255).astype(np.uint8)

    # Invert if MONOCHROME1
    photometric = getattr(ds, "PhotometricInterpretation", "").upper()
    if "MONOCHROME1" in photometric:
        pixel = 255 - pixel

    return Image.fromarray(pixel, mode="L")


def _load_image(path: Union[str, Path], image_mode: str = "L") -> Image.Image:
    """
    Load image from path. If it's a DICOM, use pydicom; otherwise use PIL.Image.
    image_mode: 'L' for grayscale, 'RGB' for color conversion after load.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".dcm":
        img = _load_dicom_as_pil(path)
    else:
        img = Image.open(path)
        # If the source has alpha or palette, convert to appropriate mode first
        if image_mode.upper() == "L":
            img = img.convert("L")
        elif image_mode.upper() == "RGB":
            img = img.convert("RGB")
        else:
            # leave as is
            pass
        return img

    # For DICOM-loaded PIL, convert to requested mode if needed
    if image_mode.upper() == "RGB":
        img = img.convert("RGB")
    elif image_mode.upper() == "L":
        # already L
        pass
    return img


class MimicCxrPairedDataset(Dataset):
    """
    Dataset yielding paired (image, caption) based on:
      - metadata CSV columns: 'dicom_id','subject_id','study_id', optionally 'ViewPosition'
      - reports_root structure: files/pXX/p{subject_id}/s{study_id}.txt
      - images_root structure:  files/pXX/p{subject_id}/s{study_id}/{dicom_id}.{ext}
        where ext is one of ('.png','.jpg','.jpeg','.dcm') by default.
    """

    def __init__(
        self,
        image_encoder_name: str,
        dataframe: pd.DataFrame,
        reports_root: Union[str, Path],
        images_root: Union[str, Path],

        image_mode: str = "L",
        prefer_image_exts: Optional[Sequence[str]] = None,
        fallback_to_any_image_in_study: bool = True,
        verify_paths_on_init: bool = False,
        fail_on_missing: bool = False,
        transform: Optional[Callable] = None,
        verbose: bool = False,
    ):
        self.df = dataframe.reset_index(drop=True).copy()
        self.reports_root = Path(reports_root)
        self.images_root = Path(images_root)

        self.image_mode = image_mode
        self.prefer_image_exts = tuple(
            (prefer_image_exts or [".png", ".jpg", ".jpeg", ".dcm"])
        )
        self.fallback_to_any_image_in_study = fallback_to_any_image_in_study
        self.fail_on_missing = fail_on_missing
        self.transform = transform
        self.verbose = verbose

        # Simple caches for path resolution
        self._report_cache: Dict[Tuple[str, str], Optional[Path]] = {}
        self._image_cache: Dict[
            str, Optional[Path]
        ] = {}  # key by dicom_id (unique per row)

        required_cols = {"dicom_id", "subject_id", "study_id"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"DataFrame is missing required columns: {missing}")

        if verify_paths_on_init:
            self._filter_rows_with_missing_paths()

        from src.models.m3_jepa.vision_handlers import VisionModelFactory

        # Infer image size from transform to avoid redundant tracking
        inferred_size = self._infer_image_size_from_transform(transform)

        self.vision_model = VisionModelFactory.create_handler(model_name=image_encoder_name)
        self.vision_model.load_preprocessor(
            model_name=image_encoder_name, 
            return_preprocessor=False, 
            image_size=inferred_size
        )

    def _infer_image_size_from_transform(self, transform: Any) -> Optional[int]:
        """Infers the target image size from a torchvision transform object."""
        if transform is None:
            return None
        # Handle Compose (works for both v1 and v2)
        transforms_list = getattr(transform, "transforms", [])
        for t in transforms_list:
            if hasattr(t, "size"):
                size = t.size
                if isinstance(size, (list, tuple, torch.Size)):
                    return size[0]
                return size
        return None

    def _filter_rows_with_missing_paths(self) -> None:
        keep_indices: List[int] = []
        for i, row in self.df.iterrows():
            report_path = self._resolve_report_path(row)
            image_path = self._resolve_image_path(row)
            ok = (report_path is not None) and (image_path is not None)
            if ok:
                keep_indices.append(i)
            elif self.verbose:
                sid = str(row["subject_id"])
                stid = str(row["study_id"])
                did = str(row["dicom_id"])
                print(
                    f"[MimicCxrPairedDataset] Skipping missing sample subject={sid}, study={stid}, dicom={did}"
                )
        before = len(self.df)
        self.df = self.df.iloc[keep_indices].reset_index(drop=True)
        if self.verbose:
            print(
                f"[MimicCxrPairedDataset] Verified paths. Kept {len(self.df)}/{before} rows."
            )

    def _resolve_report_path(self, row: pd.Series) -> Optional[Path]:
        key = (str(row["subject_id"]), str(row["study_id"]))
        if key in self._report_cache:
            return self._report_cache[key]
        p = _build_report_path(self.reports_root, row["subject_id"], row["study_id"])
        if not p.exists():
            self._report_cache[key] = None
            return None
        self._report_cache[key] = p
        return p

    def _resolve_image_path(self, row: pd.Series) -> Optional[Path]:
        dicom_id = str(row["dicom_id"])
        if dicom_id in self._image_cache:
            return self._image_cache[dicom_id]
        p = _find_image_path_with_fallback(
            self.images_root,
            row["subject_id"],
            row["study_id"],
            dicom_id,
            self.prefer_image_exts,
            fallback_to_any_image_in_study=self.fallback_to_any_image_in_study,
        )
        self._image_cache[dicom_id] = p
        return p

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Union[str, torch.Tensor]]:
        row = self.df.iloc[idx]
        subject_id = str(row["subject_id"])
        study_id = str(row["study_id"])
        dicom_id = str(row["dicom_id"])
        view = (
            str(row["ViewPosition"])
            if "ViewPosition" in row and not pd.isna(row["ViewPosition"])
            else ""
        )

        # Resolve report
        report_path = self._resolve_report_path(row)
        if report_path is None:
            msg = f"Report not found for subject={subject_id}, study={study_id}"
            if self.fail_on_missing:
                raise FileNotFoundError(msg)
            if self.verbose:
                print(f"[MimicCxrPairedDataset] {msg}")
            caption = ""
        else:
            with open(report_path, "r", encoding="utf-8", errors="ignore") as f:
                report_text = f.read()
                caption = extract_findings_or_impression(report_text)
                caption = clean_caption_text(caption)

        # Resolve image
        image_path = self._resolve_image_path(row)
        if image_path is None:
            msg = f"Image not found for subject={subject_id}, study={study_id}, dicom={dicom_id}"
            if self.fail_on_missing:
                raise FileNotFoundError(msg)
            if self.verbose:
                print(f"[MimicCxrPairedDataset] {msg}")
            # Create a dummy 1x1 black image to keep pipeline running
            img = Image.new(self.image_mode, (1, 1))
        else:
            img = _load_image(image_path, image_mode=self.image_mode)

        # Apply augmentation if provided
        if self.transform is not None:
            img = self.transform(img)

        img_tensor = self.vision_model.process_image(img)





        sample: Dict[str, Union[str, torch.Tensor, int]] = {
            "image": img_tensor,
            "caption": caption,
            "subject_id": subject_id,
            "study_id": int(study_id),
            "dicom_id": dicom_id,
            "view": view,
        }
        # Optional for debugging
        if image_path is not None:
            sample["image_path"] = str(image_path)  # type: ignore
        if report_path is not None:
            sample["report_path"] = str(report_path)  # type: ignore

        return sample


def default_collate_fn(
    batch: List[Dict[str, Union[str, torch.Tensor]]],
) -> Dict[str, Union[List[str], torch.Tensor, List[str]]]:
    """
    Collate function that:
      - stacks 'image' tensors if they are tensors, otherwise leaves as list (if transforms return PIL)
      - keeps 'caption' as a list[str]
      - keeps metadata fields as lists[str]
    """
    images = [b["image"] for b in batch]
    if torch.is_tensor(images[0]):
        images_tensor = torch.stack(images, dim=0)  # type: ignore[arg-type]
    else:
        images_tensor = images  # type: ignore[assignment]

    captions = [str(b["caption"]) for b in batch]
    subject_ids = [str(b["subject_id"]) for b in batch]
    study_ids = [int(b["study_id"]) for b in batch]
    dicom_ids = [str(b["dicom_id"]) for b in batch]
    views = [str(b.get("view", "")) for b in batch]

    out: Dict[str, Union[List[str], torch.Tensor, List[int]]] = {
        "images": images_tensor,  # Tensor or List[PIL.Image]
        "captions": captions,
        "subject_id": subject_ids,
        "study_id": study_ids,
        "dicom_id": dicom_ids,
        "view": views,
    }

    # Optionally include paths if present
    if "image_path" in batch[0]:
        out["image_path"] = [str(b.get("image_path", "")) for b in batch]  # type: ignore[index]
    if "report_path" in batch[0]:
        out["report_path"] = [str(b.get("report_path", "")) for b in batch]  # type: ignore[index]

    return out


class MimicCxrDataModule(pl.LightningDataModule):
    """
    Lightning DataModule for paired chest X-ray images and free-text reports.

    Parameters:
      - metadata_csv: Path to metadata.csv with at least columns: dicom_id, subject_id, study_id (and optionally ViewPosition)
      - image_encoder_name: Name of the image encoder to use.
      - reports_root: Root directory containing reports in files/pXX/p{subject_id}/s{study_id}.txt
      - images_root: Root directory containing images in files/pXX/p{subject_id}/s{study_id}/...
      - split_col: Optional name of column in metadata used to define dataset split ('train', 'val', 'test').
      - train_frac/val_frac/test_frac: Fractions to split if split_col is not provided; must sum to 1.0
      - seed: Random seed for deterministic splits when split_col is not provided.
      - filter_fn: Optional callable(df) -> df to pre-filter rows (e.g., only frontal views)
      - verify_paths_on_init: If True, drop rows without resolvable image or report files during dataset construction.
      - fail_on_missing: If True, __getitem__ raises if a specific sample files are missing; else returns dummy image/empty caption.
      - prefer_image_exts: Tuple of preferred extensions to probe in order, default ('.png', '.jpg', '.jpeg', '.dcm')
      - image_mode: 'L' (grayscale) or 'RGB' for image loader conversion.
      - train_transforms: Optional callable/transform object to apply to training images (e.g. torchvision.transforms.Compose).
    """

    def __init__(
        self,
        image_encoder_name: str,
        metadata_csv: Union[str, Path],
        reports_root: Union[str, Path],
        images_root: Union[str, Path],
        batch_size: int = 32,
        num_workers: int = 4,

        split_col: Optional[str] = None,
        train_frac: float = 0.8,
        val_frac: float = 0.1,
        test_frac: float = 0.1,
        seed: int = 42,
        filter_fn: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
        verify_paths_on_init: bool = False,
        fail_on_missing: bool = False,
        prefer_image_exts: Optional[Sequence[str]] = None,
        image_mode: str = "L",
        persistent_workers: bool = True,
        pin_memory: bool = False,
        collate_fn: Optional[Callable] = None,
        verbose: bool = False,
        train_transforms: Optional[Callable] = None,
        overfit: Optional[int] = None
    ):
        super().__init__()
        self.image_encoder_name = image_encoder_name

        self.metadata_csv = Path(metadata_csv)
        self.reports_root = Path(reports_root)
        self.images_root = Path(images_root)
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.split_col = split_col
        self.train_frac = train_frac
        self.val_frac = val_frac
        self.test_frac = test_frac
        self.seed = seed
        self.filter_fn = filter_fn
        self.verify_paths_on_init = verify_paths_on_init
        self.fail_on_missing = fail_on_missing
        self.prefer_image_exts = tuple(
            (prefer_image_exts or [".png", ".jpg", ".jpeg", ".dcm"])
        )
        self.image_mode = image_mode
        self.persistent_workers = persistent_workers if num_workers > 0 else False
        self.pin_memory = pin_memory
        self._collate_fn = collate_fn or default_collate_fn
        self.verbose = verbose
        self.train_transforms = train_transforms
        self.overfit = overfit

        # Sets during setup
        self.train_dataset: Optional[MimicCxrPairedDataset] = None
        self.val_dataset: Optional[MimicCxrPairedDataset] = None
        self.test_dataset: Optional[MimicCxrPairedDataset] = None

    def _make_dataset(self, df: pd.DataFrame, transform: Optional[Callable] = None) -> MimicCxrPairedDataset:
        return MimicCxrPairedDataset(
            dataframe=df,
            image_encoder_name=self.image_encoder_name,
            reports_root=self.reports_root,
            images_root=self.images_root,

            image_mode=self.image_mode,
            prefer_image_exts=self.prefer_image_exts,
            fallback_to_any_image_in_study=True,
            verify_paths_on_init=self.verify_paths_on_init,
            fail_on_missing=self.fail_on_missing,
            transform=transform,
            verbose=self.verbose,
        )



    def setup(self, stage: Optional[str] = None):
        import torch

        df = pd.read_csv(self.metadata_csv)

        # Optional filter hook
        if self.filter_fn is not None:
            df = self.filter_fn(df)

        if self.split_col and self.split_col in df.columns:
            train_df = df[df[self.split_col] == "train"].reset_index(drop=True)
            val_df = df[df[self.split_col] == "val"].reset_index(drop=True)
            test_df = df[df[self.split_col] == "test"].reset_index(drop=True)
        else:
            # Patient-level split by subject_id using torch.Generator for reproducibility
            unique_subjects = df["subject_id"].unique()
            g = torch.Generator()
            # If you want to set the seed, do it outside via pl.seed_everything()
            perm = torch.randperm(len(unique_subjects), generator=g).numpy()
            shuffled_subjects = unique_subjects[perm]

            n = len(shuffled_subjects)
            n_train = int(round(self.train_frac * n))
            n_val = int(round(self.val_frac * n))
            n_test = n - n_train - n_val

            train_subjects = set(shuffled_subjects[:n_train])
            val_subjects = set(shuffled_subjects[n_train : n_train + n_val])
            test_subjects = set(shuffled_subjects[n_train + n_val :])

            def assign_split(sid):
                if sid in train_subjects:
                    return "train"
                elif sid in val_subjects:
                    return "val"
                else:
                    return "test"

            df["__split"] = df["subject_id"].apply(assign_split)
            train_df = df[df["__split"] == "train"].reset_index(drop=True)
            val_df = df[df["__split"] == "val"].reset_index(drop=True)
            test_df = df[df["__split"] == "test"].reset_index(drop=True)

        if self.overfit is not None:
            # self.overfit expresses the number of BATCHES to overfit to
            target_samples = self.overfit * self.batch_size
            unique_studies = df["study_id"].unique()
            
            # We need to pick enough unique studies to satisfy the requested number of samples
            study_counts = df.groupby("study_id").size()
            cumulative_samples = 0
            num_studies_needed = 0
            for study_id in unique_studies:
                cumulative_samples += study_counts[study_id]
                num_studies_needed += 1
                if cumulative_samples >= target_samples:
                    break
            
            subset_studies = unique_studies[:num_studies_needed]
            df = df[df["study_id"].isin(subset_studies)].reset_index(drop=True)
            
            # Split remains 100% train for overfit
            train_df = df
            val_df = df
            if self.verbose:
                print(f"[MimicCxrDataModule] OVERFIT MODE: {len(df)} rows from {len(subset_studies)} unique studies to satisfy {self.overfit} batches.")

        self.train_dataset = self._make_dataset(train_df, transform=self.train_transforms)
        self.val_dataset = self._make_dataset(val_df, transform=None)
        self.test_dataset = self._make_dataset(test_df, transform=None)

        if self.verbose:
            print(
                f"[MimicCxrDataModule] Datasets prepared: "
                f"train={len(self.train_dataset)}, val={len(self.val_dataset)}, test={len(self.test_dataset)}"
            )

    def train_dataloader(self) -> DataLoader:
        assert self.train_dataset is not None, (
            "Call setup() before requesting dataloaders."
        )
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_fn,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        assert self.val_dataset is not None, (
            "Call setup() before requesting dataloaders."
        )
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_fn,
            drop_last=True,
        )

    def test_dataloader(self) -> DataLoader:
        assert self.test_dataset is not None, (
            "Call setup() before requesting dataloaders."
        )
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_fn,
        )






