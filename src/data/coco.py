from typing import Any, Dict, Optional, Literal
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from torchvision import transforms
from lightning import LightningDataModule
import os
import requests
from zipfile import ZipFile
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.m3_jepa.vision_handlers import VisionModelFactory
from src.utils import RankedLogger

logger = RankedLogger(__name__)

import asyncio
import aiohttp
from tqdm import tqdm
import time
import subprocess


class COCODataModule(LightningDataModule):
    """`LightningDataModule` for the COCO dataset.

    COCO (Common Objects in Context) dataset contains images with object detection, segmentation,
    and keypoint annotations. This module loads the dataset, applies transformations,
    and provides dataloaders for training, validation, and testing.

    Official dataset link: https://cocodataset.org/
    """

    def __init__(
        self,
        data_dir: str = "data/coco/",
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = True,
        version: Literal["2017", "2014"] = "2014",
        image_encoder_name: str = "facebook/dinov2-small",
        image_size: Optional[int] = None,
    ) -> None:
        """Initialize the COCODataModule.

        :param data_dir: Directory where COCO images and annotations are stored.
        :param batch_size: Number of samples per batch.
        :param num_workers: Number of worker threads for data loading.
        :param pin_memory: Whether to pin memory (recommended for GPU).
        :param version: Which year version of data to download
        :param image_encoder_name: Name of the image encoder to use for preprocessing.
        :param image_size: Optional target size for image resizing.
        """
        super().__init__()
        self.save_hyperparameters()

        self.data_train: Optional[CocoDetection] = None
        self.data_val: Optional[CocoDetection] = None
        self.data_test: Optional[CocoDetection] = None
        self.vision_handler: Optional[Any] = None

        self.download_links = {
            "2014": {
                "images": "http://images.cocodataset.org/zips/train2014.zip",
                "annotations": {
                    "trainval": "http://images.cocodataset.org/annotations/annotations_trainval2014.zip",
                    "test": "http://images.cocodataset.org/annotations/image_info_test2014.zip",
                },
            },
            "2017": {
                "images": "http://images.cocodataset.org/zips/train2017.zip",
                "annotations": {
                    "trainval": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                    "test": "http://images.cocodataset.org/annotations/image_info_test2017.zip",  # this link does not exist
                },
            },
        }

    async def _async_download_and_extract(
        self,
        session: aiohttp.ClientSession,
        url: str,
        dest_dir: str,
        check_folder: Optional[str] = None,
        max_retries: int = 3,
    ):
        local_filename = url.split("/")[-1]
        local_path = os.path.join(dest_dir, local_filename)

        if check_folder and os.path.exists(os.path.join(dest_dir, check_folder)):
            logger.info(f"{check_folder} already exists, skipping download.")
            return

        if os.path.exists(local_path):
            logger.info(f"{local_path} already exists, skipping download.")
            return

        for retry in range(max_retries):
            try:
                logger.info(f"Downloading {url} (attempt {retry + 1}/{max_retries})...")
                async with session.get(url) as r:
                    r.raise_for_status()
                    total_size = int(r.headers.get("Content-Length", 0))
                    with open(local_path, "wb") as f:
                        with tqdm(
                            desc=local_filename,
                            total=total_size,
                            unit="B",
                            unit_scale=True,
                            unit_divisor=1024,
                        ) as pbar:
                            async for chunk in r.content.iter_chunked(8192):
                                f.write(chunk)
                                pbar.update(len(chunk))

                if local_filename.endswith(".zip"):
                    logger.info(f"Extracting {local_filename} using system unzip...")
                    try:
                        # Use the `unzip` command-line utility
                        subprocess.run(
                            ["unzip", "-o", local_path, "-d", dest_dir],
                            check=True,
                            capture_output=True,
                        )  # -o overwrites existing files
                        # Check if extraction was successful
                        json_file = os.path.join(
                            dest_dir, "annotations", "image_info_test2014.json"
                        )
                        if not os.path.exists(json_file):
                            raise Exception(
                                f"Extraction failed: {json_file} not found after extracting {local_filename}"
                            )
                        logger.info(f"Successfully extracted {local_filename}")
                        return  # Success!

                    except subprocess.CalledProcessError as e:
                        logger.error(
                            f"Error extracting {local_filename} using unzip: {e.stderr.decode()}"
                        )
                        if os.path.exists(local_path):
                            os.remove(
                                local_path
                            )  # Remove potentially corrupted zip file
                        raise  # re-raise the exception for retry
                return  # Download and extraction (if zip) successful

            except Exception as e:
                logger.error(
                    f"Error downloading {url} (attempt {retry + 1}/{max_retries}): {e}"
                )
                if retry < max_retries - 1:
                    wait_time = 2**retry  # Exponential backoff
                    logger.info(f"Waiting {wait_time} seconds before retrying...")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"Max retries exceeded for {url}.  Download failed.")
                    raise  # Re-raise the exception after all retries fail

    async def _download_all(self, links, dest_dir, year):
        async with aiohttp.ClientSession() as session:
            tasks = []
            for split in ["train", "val", "test"]:
                zip_url = f"http://images.cocodataset.org/zips/{split}{year}.zip"
                folder_name = f"{split}{year}"
                tasks.append(
                    self._async_download_and_extract(
                        session, zip_url, dest_dir, check_folder=folder_name
                    )
                )

            ann_links = links["annotations"]
            tasks.append(
                self._async_download_and_extract(
                    session, ann_links["trainval"], dest_dir, check_folder="annotations"
                )
            )
            # Do not pass a check_folder, because we are checking for a file
            tasks.append(
                self._async_download_and_extract(
                    session, ann_links["test"], dest_dir, check_folder=None
                )
            )
            await asyncio.gather(*tasks)

    def prepare_data(self) -> None:
        """Prepare COCO dataset (download images and annotations if needed)."""
        os.makedirs(self.hparams.data_dir, exist_ok=True)
        year = self.hparams.version
        links = self.download_links[year]

        try:
            asyncio.run(self._download_all(links, self.hparams.data_dir, year))
        except Exception as e:
            logger.error(f"Failed to prepare data: {e}")
            raise  # Re-raise the exception so the program stops

    def setup(self, stage: Optional[str] = None) -> None:
        """Load the dataset and apply transformations."""
        year = self.hparams.version
        ann_dir = os.path.join(self.hparams.data_dir, "annotations")
        train_ann_file = os.path.join(ann_dir, f"captions_train{year}.json")
        val_ann_file = os.path.join(ann_dir, f"captions_val{year}.json")
        test_ann_file = os.path.join(
            self.hparams.data_dir, "annotations", "image_info_test2014.json"
        )

        # Initialize vision handler for preprocessing
        self.vision_handler = VisionModelFactory.create_handler(self.hparams.image_encoder_name)
        self.vision_handler.load_preprocessor(
            self.hparams.image_encoder_name, 
            image_size=self.hparams.image_size
        )
        
        # Define transform using vision handler
        transform = self.vision_handler.process_image

        if stage in (None, "fit"):
            try:
                self.data_train = CocoDetection(
                    root=os.path.join(self.hparams.data_dir, f"train{year}"),
                    annFile=train_ann_file,
                    transform=transform,
                )
                self.data_val = CocoDetection(
                    root=os.path.join(self.hparams.data_dir, f"val{year}"),
                    annFile=val_ann_file,
                    transform=transform,
                )
            except Exception as e:
                logger.error(f"Failed to load training/validation data: {e}")
                raise

        if stage == "test":
            try:
                self.data_test = CocoDetection(
                    root=os.path.join(self.hparams.data_dir, f"test{year}"),
                    annFile=test_ann_file,
                    transform=transform,
                )
            except Exception as e:
                logger.error(f"Failed to load test data: {e}")
                raise

    def train_dataloader(self) -> DataLoader:
        """Return the training dataloader."""
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            collate_fn=self.coco_collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        """Return the validation dataloader."""
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=self.coco_collate_fn,
        )

    def test_dataloader(self) -> Optional[DataLoader]:
        """Return the test dataloader (if available)."""
        if self.data_test is not None:
            return DataLoader(
                dataset=self.data_test,
                batch_size=self.hparams.batch_size,
                num_workers=self.hparams.num_workers,
                pin_memory=self.hparams.pin_memory,
                shuffle=False,
                collate_fn=self.coco_collate_fn,
            )
        return None

    def teardown(self, stage: Optional[str] = None) -> None:
        """Clean up resources after training/testing."""
        pass

    def state_dict(self) -> Dict[Any, Any]:
        """Save state dictionary (not needed for this DataModule)."""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load state dictionary (not needed for this DataModule)."""
        pass

    def coco_collate_fn(self, batch):
        """Custom collate function to match M3-JEPA dictionary structure."""
        images, targets = zip(*batch)
        
        images_tensor = torch.stack(images, dim=0)
        
        # Each target is a list of COCO annotations. 
        # We join all captions for a single image into one string.
        captions = []
        for target in targets:
            image_captions = [ann["caption"] for ann in target if "caption" in ann]
            captions.append(" ".join(image_captions) if image_captions else "an image")
            
        return {
            "images": images_tensor,
            "captions": captions
        }


# if __name__ == "__main__":
#     coco_dm = COCODataModule()
#     coco_dm.prepare_data()
#     coco_dm.setup("fit")

#     train_loader = coco_dm.train_dataloader()
#     for images, targets in train_loader:
#         print("Batch size:", len(images))
#         break
