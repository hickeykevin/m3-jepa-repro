from typing import Optional

from abc import ABC, abstractmethod
from typing import List
import torch
import pandas as pd


class SampleCollectorInterface(ABC):
    """Abstract interface for sample collectors."""

    @abstractmethod
    def collect_samples(self, images: torch.Tensor, captions: List[str]):
        """Collect sample images and captions."""
        pass

    @abstractmethod
    def add_captions_to_dataframe(self, captions: List[str], batch_idx: int):
        """Add captions to the comprehensive dataframe."""
        pass

    @abstractmethod
    def has_samples(self) -> bool:
        """Check if samples have been collected."""
        pass

    @abstractmethod
    def get_samples(self) -> tuple[List[torch.Tensor], List[str]]:
        """Get collected samples."""
        pass

    @abstractmethod
    def reset(self):
        """Reset all collected data."""
        pass


class DummySampleCollector(SampleCollectorInterface):
    """Null object implementation of SampleCollector that does nothing."""

    max_samples = 2  # placeholder

    def collect_samples(self, images: torch.Tensor, captions: List[str]):
        """Do nothing - samples not needed when logging is disabled."""
        pass

    def add_captions_to_dataframe(self, captions: List[str], batch_idx: int):
        """Do nothing - dataframe not needed when logging is disabled."""
        pass

    def has_samples(self) -> bool:
        """Always return False since no samples are collected."""
        return False

    def get_samples(self) -> tuple[List[torch.Tensor], List[str]]:
        """Return empty lists since no samples are collected."""
        return [], []

    def reset(self):
        """Do nothing - nothing to reset."""
        pass


class SampleCollector(SampleCollectorInterface):
    """Collects and manages sample data for visualization purposes."""

    def __init__(self, max_samples: int = 16):
        self.max_samples = max_samples
        self.sample_images: List[torch.Tensor] = []
        self.sample_captions: List[str] = []
        self.all_captions: Optional[pd.DataFrame] = None

    def collect_samples(self, images: torch.Tensor, captions: List[str]):
        """Collect sample images and captions if not already collected."""
        if len(self.sample_images) == 0 and len(self.sample_captions) == 0:
            self.sample_images = images[: self.max_samples]
            self.sample_captions = captions[: self.max_samples]

    def add_captions_to_dataframe(self, captions: List[str], batch_idx: int):
        """Add captions to the comprehensive dataframe."""
        if self.all_captions is None:
            self.all_captions = pd.DataFrame(columns=["caption"])

        for idx, caption in enumerate(captions):
            df_idx = batch_idx * len(captions) + idx
            self.all_captions.loc[df_idx] = caption

    def has_samples(self) -> bool:
        """Check if samples have been collected."""
        return len(self.sample_images) > 0 and len(self.sample_captions) > 0

    def get_samples(self) -> tuple[List[torch.Tensor], List[str]]:
        """Get collected samples."""
        return self.sample_images, self.sample_captions

    def reset(self):
        """Reset all collected data."""
        self.sample_images.clear()
        self.sample_captions.clear()
        self.all_captions = None
