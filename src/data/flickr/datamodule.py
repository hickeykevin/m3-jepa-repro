from typing import Any, Dict, Optional, List
import torch
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision.datasets import Flickr30k
from lightning import LightningDataModule
import os
import csv
import rootutils
from typing_extensions import Literal

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.m3_jepa.vision_handlers import VisionModelFactory
from src.utils import RankedLogger

logger = RankedLogger(__name__)


class FlickrDataModule(LightningDataModule):
    """`LightningDataModule` for the Flickr30k dataset.
    
    This module loads the Flickr30k dataset using torchvision, applies transformations,
    and provides dataloaders for training, validation, and testing.
    """

    def __init__(
        self,
        data_dir: str = "data/flickr/",
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = True,
        image_encoder_name: str = "facebook/dinov2-small",
        image_size: Optional[int] = None,
        train_val_test_split: List[float] = [0.8, 0.1, 0.1],
        seed: int = 42,
    ) -> None:
        """Initialize the FlickrDataModule.

        :param data_dir: Directory where Flickr30k images and captions.txt are stored.
        :param batch_size: Number of samples per batch.
        :param num_workers: Number of worker threads for data loading.
        :param pin_memory: Whether to pin memory (recommended for GPU).
        :param image_encoder_name: Name of the image encoder to use for preprocessing.
        :param image_size: Optional target size for image resizing.
        :param train_val_test_split: Ratios for splitting the dataset [train, val, test].
        :param seed: Random seed for splitting.
        """
        super().__init__()
        self.save_hyperparameters()

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self.vision_handler: Optional[Any] = None
        
        self.images_dir = os.path.join(self.hparams.data_dir, "images")
        self.captions_file = os.path.join(self.hparams.data_dir, "captions.txt")
        self.formatted_ann_file = os.path.join(self.hparams.data_dir, "annotations.token")

    def prepare_data(self) -> None:
        """Prepare Flickr30k dataset (format annotations if needed)."""
        if not os.path.exists(self.images_dir):
            raise FileNotFoundError(f"Images directory not found at {self.images_dir}")
        if not os.path.exists(self.captions_file):
            raise FileNotFoundError(f"Captions file not found at {self.captions_file}")

        # Convert captions.txt (CSV) to annotations.token (Flickr30k format) if not exists
        if not os.path.exists(self.formatted_ann_file):
            logger.info(f"Converting {self.captions_file} to {self.formatted_ann_file}...")
            try:
                self._convert_captions_format()
            except Exception as e:
                logger.error(f"Failed to convert captions: {e}")
                raise

    def _convert_captions_format(self):
        """Converts CSV format 'image,caption' to 'image#i\tcaption'."""
        
        with open(self.captions_file, 'r', encoding='utf-8') as infile, \
             open(self.formatted_ann_file, 'w', encoding='utf-8') as outfile:
            
            # Skip header if present (assuming line 1 is header based on previous observation)
            # The previous observation showed "image,caption" as first line.
            # We can sniff or just read.
            reader = csv.reader(infile)
            header = next(reader, None)
            
            # Simple check if header looks like header
            if header and header[0].strip().lower() != 'image':
                # If possibly not header, reset (unlikely given "image,caption")
                infile.seek(0)
                reader = csv.reader(infile)

            current_image = None
            caption_counter = 0
            
            for row in reader:
                if not row or len(row) < 2:
                    continue
                    
                image_name = row[0].strip()
                caption = row[1].strip().replace("\n", " ").replace("\t", " ")
                
                # Skip rows with empty captions (data quality issue in source)
                if not caption:
                    logger.warning(f"Skipping empty caption for image: {image_name}")
                    continue
                
                if image_name != current_image:
                    current_image = image_name
                    caption_counter = 0
                else:
                    caption_counter += 1
                
                # Format: image.jpg#0\tcaption
                outfile.write(f"{image_name}#{caption_counter}\t{caption}\n")
                
        logger.info("Conversion complete.")

    def setup(self, stage: Optional[str] = None) -> None:
        """Load the dataset and apply transformations."""
        
        # Initialize vision handler for preprocessing
        self.vision_handler = VisionModelFactory.create_handler(self.hparams.image_encoder_name)
        self.vision_handler.load_preprocessor(
            self.hparams.image_encoder_name, 
            image_size=self.hparams.image_size
        )
        
        # Define transform using vision handler
        transform = self.vision_handler.process_image

        if stage in (None, "fit", "validate", "test"):
            try:
                full_dataset = Flickr30k(
                    root=self.images_dir,
                    ann_file=self.formatted_ann_file,
                    transform=transform,
                )
                
                # Split dataset
                total_size = len(full_dataset)
                train_split, val_split, test_split = self.hparams.train_val_test_split
                
                # Normalize splits just in case
                total_split = sum(self.hparams.train_val_test_split)
                train_len = int(total_size * train_split / total_split)
                val_len = int(total_size * val_split / total_split)
                test_len = total_size - train_len - val_len
                
                self.data_train, self.data_val, self.data_test = random_split(
                    full_dataset, 
                    [train_len, val_len, test_len],
                    generator=torch.Generator().manual_seed(self.hparams.seed)
                )
                
            except Exception as e:
                logger.error(f"Failed to load Flickr30k dataset: {e}")
                raise

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            collate_fn=self.flickr_collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=self.flickr_collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=self.flickr_collate_fn,
        )

    def flickr_collate_fn(self, batch):
        """Custom collate function to match M3-JEPA dictionary structure."""
        images, targets = zip(*batch)
        
        images_tensor = torch.stack(images, dim=0)
        
        # Flickr30k targets are lists of strings (all captions for the image).
        # M3-JEPA expects a list of strings (one joined string per image) 
        # OR M3-JEPA's _ingest_batch+extract handles list of dicts.
        # COCO module does: " ".join(captions)
        
        captions = []
        for target_list in targets:
            # target_list is List[str]
            captions.append(" ".join(target_list) if target_list else "an image")
            
        return {
            "images": images_tensor,
            "captions": captions
        }
