from typing import List, Dict, Optional
from src.utils.metrics import RecallAtK, CaptionAttributeAccuracy

from torchmetrics import MetricCollection
import torch


class MetricsManager:
    """Manages metric collections for validation and test phases."""

    def __init__(self, proxy_tasks: List[str], recall_ks: List[int], use_synthetic_attrs: bool = False):
        self.proxy_tasks = proxy_tasks
        self.recall_ks = recall_ks
        self.use_synthetic_attrs = use_synthetic_attrs

        self.val_metric_collections = {}
        for task in proxy_tasks:
            metrics = {f"val/{task}_R@{k}": RecallAtK(k) for k in recall_ks}
            
            if task == "image2text" and self.use_synthetic_attrs:
                for attr in ["color", "shape", "background", "region"]:
                    metrics[f"val/{task}_acc_{attr}"] = CaptionAttributeAccuracy(attribute=attr)
            
            self.val_metric_collections[task] = MetricCollection(metrics)
        self.test_metric_collections = {
            task: MetricCollection(
                {f"test/{task}_R@{k}": RecallAtK(k) for k in recall_ks}
            )
            for task in proxy_tasks
        }


    def update_val_metrics(
        self,
        task: str,
        pred_emb: torch.Tensor,
        target_emb: torch.Tensor,
        captions: List[str],
        study_ids: Optional[torch.Tensor] = None,
    ):
        """Update validation metrics for a specific task."""
        # For RecallAtK, we pass study_ids if available
        # we assume source and target IDs are the same for the paired evaluation
        self.val_metric_collections[task].update(
            source_embs=pred_emb, 
            target_embs=target_emb, 
            source_ids=study_ids,
            target_ids=study_ids,
            target_captions=captions
        )

    def update_test_metrics(
        self, 
        task: str, 
        pred_emb: torch.Tensor, 
        target_emb: torch.Tensor,
        study_ids: Optional[torch.Tensor] = None,
    ):
        """Update test metrics for a specific task."""
        self.test_metric_collections[task].update(
            source_embs=pred_emb, 
            target_embs=target_emb,
            source_ids=study_ids,
            target_ids=study_ids
        )

    def compute_val_metrics(self) -> Dict[str, torch.Tensor]:
        """Compute all validation metrics WITHOUT resetting them."""
        all_metrics = {}
        sweep_metric = 0.0
        for task, metric_collection in self.val_metric_collections.items():
            metrics = metric_collection.compute()
            all_metrics.update(metrics)
            
            # Add to sweep metric (sum of R@1)
            r1_key = f"val/{task}_R@1"
            if r1_key in metrics:
                sweep_metric += metrics[r1_key]
        
        all_metrics["sweep_metric"] = sweep_metric
        return all_metrics

    def compute_test_metrics(self) -> Dict[str, torch.Tensor]:
        """Compute all test metrics WITHOUT resetting them."""
        all_metrics = {}
        for task, metric_collection in self.test_metric_collections.items():
            metrics = metric_collection.compute()
            all_metrics.update(metrics)
        return all_metrics

    def reset_val_metrics(self):
        """Reset all validation metrics."""
        for metric_collection in self.val_metric_collections.values():
            metric_collection.reset()

    def reset_test_metrics(self):
        """Reset all test metrics."""
        for metric_collection in self.test_metric_collections.values():
            metric_collection.reset()

    def compute_and_reset_test_metrics(self) -> Dict[str, torch.Tensor]:
        """Compute all test metrics and reset them (test doesn't need table logging)."""
        all_metrics = self.compute_test_metrics()
        self.reset_test_metrics()
        return all_metrics

    def to(self, device: torch.device):
        """Move all metric collections to the specified device."""
        for collection in self.val_metric_collections.values():
            collection.to(device)
        for collection in self.test_metric_collections.values():
            collection.to(device)

    def get_metric_collection(self, task: str, phase: str = "val") -> MetricCollection:
        """Get metric collection for a specific task and phase."""
        if phase == "val":
            return self.val_metric_collections[task]
        elif phase == "test":
            return self.test_metric_collections[task]
        else:
            raise ValueError(f"Unknown phase: {phase}")
