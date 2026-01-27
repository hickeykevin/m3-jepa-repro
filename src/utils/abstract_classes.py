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
