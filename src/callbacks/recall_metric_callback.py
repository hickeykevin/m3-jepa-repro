from abc import ABC, abstractmethod
from typing import List, Optional, Literal
import torch
import lightning.pytorch as pl

from src.utils.callback_utils.managers import MetricsManager
from src.utils.callback_utils.sample_collectors import (
    DummySampleCollector,
    SampleCollector,
    SampleCollectorInterface,
)
from src.utils.callback_utils.table_logger import (
    DummyWandBTableLogger,
    WandBTableLogger,
    WandBTableLoggerInterface,
)


# --- Strategy Interface & Implementations ---

class BatchProcessingStrategy(ABC):
    """Strategy for processing batches and updating metrics."""
    
    @abstractmethod
    def process_batch(
        self, 
        outputs: List[dict], 
        batch: dict, 
        metrics_manager: MetricsManager, 
        device: torch.device,
        phase: str = "val"
    ) -> None:
        pass


class OneToOneStrategy(BatchProcessingStrategy):
    """
    Standard matching: 1-to-1 correspondence. 
    Assumes batch['captions'] corresponds directly to batch['images'] by index.
    Used for COCO, Synthetic, and general datasets.
    """
    def process_batch(
        self, 
        outputs: List[dict], 
        batch: dict, 
        metrics_manager: MetricsManager, 
        device: torch.device,
        phase: str = "val"
    ) -> None:
        captions = batch.get("captions", None)
        
        for out in outputs:
            task = out["task"]
            pred_emb = out["pred_embedding"].float()
            target_emb = out["target_embedding"].float()

            if phase == "val":
                metrics_manager.update_val_metrics(
                    task=task,
                    pred_emb=pred_emb,
                    target_emb=target_emb,
                    captions=captions,
                    study_ids=None  # Index-based matching
                )
            else:
                metrics_manager.update_test_metrics(
                    task=task,
                    pred_emb=pred_emb,
                    target_emb=target_emb,
                    study_ids=None  # Index-based matching
                )


class MimicStrategy(BatchProcessingStrategy):
    """
    MIMIC-CXR matching: Many-to-One / Many-to-Many via `study_id`.
    Retrieval is considered successful if the retrieved item shares the same study_id.
    """
    def process_batch(
        self, 
        outputs: List[dict], 
        batch: dict, 
        metrics_manager: MetricsManager, 
        device: torch.device,
        phase: str = "val"
    ) -> None:
        captions = batch.get("captions", None)
        study_ids_raw = batch["study_id"]
        
        # Handle string study_ids if necessary (convert to unique integers for efficient tensor ops)
        sid_sample = study_ids_raw[0]
        if isinstance(sid_sample, str):
            # Create a stable mapping for the current batch
            unique_ids = {sid: i for i, sid in enumerate(sorted(set(study_ids_raw)))}
            study_ids = torch.tensor([unique_ids[sid] for sid in study_ids_raw], device=device)
        else:
            study_ids = torch.tensor(study_ids_raw, device=device)

        for out in outputs:
            task = out["task"]
            pred_emb = out["pred_embedding"].float()
            target_emb = out["target_embedding"].float()

            if phase == "val":
                metrics_manager.update_val_metrics(
                    task=task,
                    pred_emb=pred_emb,
                    target_emb=target_emb,
                    captions=captions,
                    study_ids=study_ids
                )
            else:
                metrics_manager.update_test_metrics(
                    task=task,
                    pred_emb=pred_emb,
                    target_emb=target_emb,
                    study_ids=study_ids
                )


# --- Main Callback Class ---

class RecallMetricCallback(pl.Callback):
    """
    Callback to compute and log recall metrics (Recall@K).
    
    Acts as a 'Builder' or 'Factory' context by selecting the appropriate 
    processing strategy based on the `dataset_name`.
    """

    def __init__(
        self,
        dataset_name: Literal["coco", "mimic", "synthetic"] = "coco",
        recall_ks: List[int] = [1, 5, 10],
        log_freq: Optional[int] = 25,
        max_samples: Optional[int] = 16,
    ):
        """
        Args:
            dataset_name: Dictates the matching strategy and metric configuration.
                          - 'coco' / 'synthetic': Uses OneToOneStrategy (index-based).
                          - 'mimic': Uses MimicStrategy (study_id-based).
                          'synthetic' also enables additional attribute accuracy metrics.
            recall_ks: List of K values for Recall@K.
            log_freq: Frequency of WandB table logging. None to disable.
            max_samples: Max samples to collect for visualization table.
        """
        super().__init__()
        self.dataset_name = dataset_name
        self.recall_ks = recall_ks
        self.log_freq = log_freq
        self.max_samples = max_samples

        # Determine configuration based on dataset
        if dataset_name == "mimic":
            self.strategy = MimicStrategy()
            self.use_synthetic_attrs = False
        elif dataset_name == "synthetic":
            self.strategy = OneToOneStrategy() # Synthetic usually implies 1-to-1 pairs of shape/desc
            self.use_synthetic_attrs = True
        else: # coco or default
            self.strategy = OneToOneStrategy()
            self.use_synthetic_attrs = False

        # Initialize loggers
        if log_freq is None:
            self.sample_collector: SampleCollectorInterface = DummySampleCollector()
            self.wandb_logger: WandBTableLoggerInterface = DummyWandBTableLogger()
        else:
            self.sample_collector = SampleCollector(max_samples=max_samples if max_samples else 16)
            self.wandb_logger = WandBTableLogger()

    def on_fit_start(self, trainer, pl_module):
        self.metrics_manager = MetricsManager(
            pl_module.hparams.proxy_tasks, 
            self.recall_ks,
            use_synthetic_attrs=self.use_synthetic_attrs
        )
        # Ensure metrics start on the correct device (if pl_module is already moved)
        if pl_module.device.type != "cpu":
             self.metrics_manager.to(pl_module.device)

    def on_validation_start(self, trainer, pl_module):
        """Ensure all metrics are on the correct device before validation starts."""
        self.metrics_manager.to(pl_module.device)

    def on_test_start(self, trainer, pl_module):
        # Re-init for testing or just move existing
        if not hasattr(self, "metrics_manager"):
             self.metrics_manager = MetricsManager(
                pl_module.hparams.proxy_tasks, 
                self.recall_ks,
                use_synthetic_attrs=self.use_synthetic_attrs
            )
        self.metrics_manager.to(pl_module.device)

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx):
        if batch_idx == 0:
            self.sample_collector.collect_samples(
                images=batch["images"],
                captions=batch["captions"],
            )

        if trainer.current_epoch == 0:
            self.sample_collector.add_captions_to_dataframe(
                captions=batch["captions"], batch_idx=batch_idx
            )

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._validate_outputs(outputs)
        self.strategy.process_batch(
            outputs, 
            batch, 
            self.metrics_manager, 
            pl_module.device, 
            phase="val"
        )

    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = self.metrics_manager.compute_val_metrics()
        pl_module.log_dict(metrics, prog_bar=True)

        if trainer.is_global_zero and self._should_log_table(trainer):
            self._log_wandb_tables(trainer, pl_module.hparams.proxy_tasks)

        self.metrics_manager.reset_val_metrics()

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._validate_outputs(outputs)
        self.strategy.process_batch(
            outputs, 
            batch, 
            self.metrics_manager, 
            pl_module.device, 
            phase="test"
        )

    def on_test_epoch_end(self, trainer, pl_module):
        metrics = self.metrics_manager.compute_and_reset_test_metrics()
        pl_module.log_dict(metrics, sync_dist=True, logger=True)

    def _validate_outputs(self, outputs):
        required_keys = ["task", "pred_embedding", "target_embedding"]
        assert all(key in out.keys() for key in required_keys for out in outputs), (
            f"Missing keys in outputs. Required: {required_keys}"
        )

    def _should_log_table(self, trainer) -> bool:
        if self.log_freq is None:
            return False
        return (trainer.current_epoch + 1) % self.log_freq == 0

    def _log_wandb_tables(self, trainer, proxy_tasks):
        for task in proxy_tasks:
            if task == "image2text" and self.sample_collector.has_samples():
                sample_images, sample_captions = self.sample_collector.get_samples()
                metric_collection = self.metrics_manager.get_metric_collection(task, "val")

                self.wandb_logger.log_image2text_table(
                    trainer=trainer,
                    metric_collection=metric_collection,
                    sample_images=sample_images,
                    sample_captions=sample_captions,
                )
