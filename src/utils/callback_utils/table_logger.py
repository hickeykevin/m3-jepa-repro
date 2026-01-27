from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torchmetrics import MetricCollection
from torchvision.utils import make_grid, save_image

import wandb
from src.utils.callback_utils.caption_analyzer import CaptionAnalyzer


class WandBTableLoggerInterface(ABC):
    """Abstract interface for WandB table loggers."""

    @abstractmethod
    def log_image2text_table(
        self,
        trainer,
        metric_collection: MetricCollection,
        sample_images: List[torch.Tensor],
        sample_captions: List[str],
        max_rows: int = 16,
    ):
        """Log an image2text retrieval table."""
        pass


class DummyWandBTableLogger(WandBTableLoggerInterface):
    """Null object implementation of WandBTableLogger that does nothing."""

    def log_image2text_table(
        self,
        trainer,
        metric_collection: MetricCollection,
        sample_images: List[torch.Tensor],
        sample_captions: List[str],
        max_rows: int = 16,
    ):
        """Do nothing - logging is disabled."""
        pass


class WandBTableLogger(WandBTableLoggerInterface):
    """Handles WandB table creation and logging for retrieval visualization."""

    def __init__(self, save_dir: Optional[Path] = None):
        self.save_dir = save_dir or Path().cwd() / "temp"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.caption_analyzer = CaptionAnalyzer()

    def log_image2text_table(
        self,
        trainer,
        metric_collection: MetricCollection,
        sample_images: List[torch.Tensor],
        sample_captions: List[str],
        max_rows: int = 16,
    ):
        """
        Log an image2text retrieval table to WandB.

        Args:
            trainer: PyTorch Lightning trainer
            metric_collection: MetricCollection containing the recall metric
            sample_images: List of sample images
            sample_captions: List of corresponding captions
            max_rows: Maximum number of rows to include in the table
        """
        logger = trainer.logger

        # Validate logger and prerequisites
        if not self._can_log_table(trainer, logger, sample_images, sample_captions):
            return

        epoch = int(trainer.current_epoch) + 1
        recall_metric = metric_collection["val/image2text_R@1"]
        all_source, all_target = recall_metric.get_all_embeddings()

        # Prepare table data
        columns = ["image", "gt_caption", "retrieved_caption", "difference"]
        data = []

        num_rows = min(len(sample_images), max_rows)
        for i in range(num_rows):
            row_data = self._create_table_row(
                image=sample_images[i],
                gt_caption=sample_captions[i],
                pred_embedding=all_source[i].unsqueeze(0),
                recall_metric=recall_metric,
                epoch=epoch,
                row_index=i,
            )
            data.append(row_data)

        # Log table with unique key per epoch
        log_key = f"image2text_val_samples_{epoch}"
        logger.log_table(key=log_key, columns=columns, data=data, step=epoch)

    def _can_log_table(
        self,
        trainer,
        logger,
        sample_images: list[torch.Tensor],
        sample_captions: list[str],
    ) -> bool:
        """Check if we can log a table given current conditions."""
        if len(sample_images) == 0 or len(sample_captions) == 0:
            return False
        if trainer.logger is None:
            return False
        if not hasattr(logger, "log_table"):
            return False
        return True

    def _create_table_row(
        self,
        image: torch.Tensor,
        gt_caption: str,
        pred_embedding: torch.Tensor,
        recall_metric,
        epoch: int,
        row_index: int,
    ) -> Tuple[wandb.Image, str, str, str]:
        """Create a single row of data for the WandB table."""
        # Get retrieved caption
        *_, closest_captions = recall_metric.get_closest_k_targets(pred_embedding, k=1)
        retrieved_caption: str | None = (
            closest_captions[0]
            if closest_captions and len(closest_captions) > 0
            else None
        )

        # Save image with epoch-specific name
        save_img_path = self.save_dir / f"epoch_{epoch}_image_{row_index}.png"
        save_image(image, save_img_path)

        # Calculate caption difference
        diff = self.caption_analyzer.caption_difference(gt_caption, retrieved_caption)

        return wandb.Image(save_img_path), gt_caption, retrieved_caption, diff
