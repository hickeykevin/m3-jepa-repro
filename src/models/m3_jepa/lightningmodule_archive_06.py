from typing import Any, Dict, Optional, Tuple, List, Literal
import torch
from lightning import LightningModule
import itertools
import random
from transformers import AutoTokenizer
from torch.optim.lr_scheduler import LambdaLR
import math
import torchmetrics

from src.models.m3_jepa.m3jepa import M3Jepa

# Configure logging
from src.utils import RankedLogger

logger: RankedLogger = RankedLogger(__name__)
from src.callbacks.retrieval_metrics import RecallAtK
from torchmetrics import MetricCollection
from src.utils import M3JEPACombinedScheduler


class LightningM3JEPA(LightningModule):
    """PyTorch Lightning wrapper for M3-JEPA model.

    This module handles training, validation, and testing of the M3-JEPA model
    with COCO dataset format (images, annotation targets) and generates text captions
    from COCO annotations for multimodal learning.
    """

    def __init__(
        self,
        # Model parameters
        image_encoder_name: str = "facebook/dinov2-small",
        text_encoder_name: str = "microsoft/phi-1_5",
        lora_layers: Optional[int] = 3,
        num_experts: int = 8,
        hidden_size: int = 512,
        k_expert: int = 2,
        dropout_rate: float = 0.1,
        predictor_type: Literal["mlp", "mmoe_mlp"] = "mmoe_mlp",
        # Training parameters
        proxy_tasks: Optional[List[str]] = None,
        iter_task: bool = False,
        prob_samp: bool = True,
        # Original M3-JEPA optimization parameters
        warmup_fraction: float = 0.1,  # 10% of total steps for warmup
        ipe_scale: float = 1.0,  # Iterations per epoch scale
        # Text2Image task parameters
        t2i_start_lr: float = 0.0,  # Starting LR (usually 0)
        t2i_lr: float = 1e-4,  # Peak LR
        t2i_final_lr: float = 1e-6,  # Final LR
        t2i_weight_decay: float = 0.005,  # Initial weight decay
        t2i_final_weight_decay: float = 1e-6,  # Final weight decay
        # Image2Text task parameters
        i2t_start_lr: float = 0.0,  # Starting LR (usually 0)
        i2t_lr: float = 1e-4,  # Peak LR
        i2t_final_lr: float = 1e-6,  # Final LR
        i2t_weight_decay: float = 0.005,  # Initial weight decay
        i2t_final_weight_decay: float = 1e-6,  # Final weight decay
        # Task probability adjustment
        base_prob: float = 0.5,
        max_prob: float = 0.8,
        min_prob: float = 0.2,
        step: float = 0.1,
        recall_ks: Optional[List[int]] = None,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Set default values
        if proxy_tasks is None:
            proxy_tasks = ["text2image", "image2text"]
        if recall_ks is None:
            recall_ks = [1, 5, 10]

        # Store model configuration for configure_model()
        self.model_config = {
            "image_encoder_name": image_encoder_name,
            "text_encoder_name": text_encoder_name,
            "lora_layers": lora_layers,
            "num_experts": num_experts,
            "hidden_size": hidden_size,
            "k_expert": k_expert,
            "dropout_rate": dropout_rate,
            "predictor_type": predictor_type,
        }

        # Initialize model as None - will be created in configure_model()
        self.model = None

        # Initialize tokenizer (lightweight)
        self.tokenizer = AutoTokenizer.from_pretrained(text_encoder_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Task management
        self.proxy_tasks = proxy_tasks
        self.iter_task = iter_task
        self.prob_samp = prob_samp

        if self.iter_task:
            self.task_iterator = itertools.cycle(proxy_tasks)

        # Task-specific optimizer parameters
        self.task_opt_params = {
            "image2text": {
                "lr": i2t_lr,
                "weight_decay": i2t_weight_decay,
                "final_lr": i2t_final_lr,
            },
            "text2image": {
                "lr": t2i_lr,
                "weight_decay": t2i_weight_decay,
                "final_lr": t2i_final_lr,
            },
        }

        # Task probability adjustment
        if self.prob_samp:
            self.prob_adjuster = ProbabilityAdjuster(
                base_prob, max_prob, min_prob, step
            )
            self.i2t_prob = base_prob
            self.t2i_prob = base_prob

        # Training state
        self.current_task = proxy_tasks[0]

        # Task-specific MetricCollections for Recall@K at k=1,5,10
        ks = [1, 5, 10]

        self.all_task_val_metrics: dict[str, Any] = {task: None for task in proxy_tasks}
        self.all_task_test_metrics: dict[str, Any] = {
            task: None for task in proxy_tasks
        }
        for prefix in proxy_tasks:
            # Val metrics for this task - with DDP-safe configuration
            val_k_metrics: dict[str, Metric] = {}
            test_k_metrics: dict[str, Metric] = {}
            for k in ks:
                val_k_metrics[f"val/{prefix}_R@{k}"] = RecallAtK(
                    k=k,
                    chunk_size=50,
                    # DDP configuration
                    sync_on_compute=True,  # Sync when compute is called
                    dist_sync_on_step=False,  # Don't sync on every update (expensive)
                )
                test_k_metrics[f"test/{prefix}_R@{k}"] = RecallAtK(
                    k=k,
                    chunk_size=50,
                    # DDP configuration
                    sync_on_compute=True,  # Sync when compute is called
                    dist_sync_on_step=False,  # Don't sync on every update (expensive)
                )
            self.all_task_val_metrics[prefix] = MetricCollection(val_k_metrics)
            self.all_task_test_metrics[prefix] = MetricCollection(test_k_metrics)

        logger.info(
            f"Initialized LightningM3JEPA with {len(proxy_tasks)} proxy tasks - model will be created in configure_model()"
        )

    def setup(self, stage: str) -> None:
        logger.info("setup")

    def configure_model(self) -> None:
        """Configure the model - called by Lightning for FSDP compatibility.

        This creates the model architecture and automatically loads encoders with default settings.
        No precision coupling - handlers use default PyTorch settings, Trainer handles precision.
        """

        logger.info("configure_model")
        if self.model is not None:
            return

        logger.info("Creating M3JEPA model with simplified encoder loading...")

        # Create model architecture with init_encoders=True (encoders loaded automatically with default settings)
        self.model: M3Jepa = M3Jepa(**self.model_config, init_encoders=True)

        logger.info(
            "Model creation complete - encoders loaded with default settings, Lightning will handle FSDP wrapping and precision"
        )

    def _extract_captions_from_annotations(
        self, targets: List[List[Dict]]
    ) -> List[List[str]]:
        """Extract all captions for each image/sample from COCO annotation targets.

        Args:
            targets: List of lists of COCO annotation dictionaries (one list per image)

        Returns:
            List of lists of caption strings (one list per image)
        """
        captions: List[List[str]] = []
        for target in targets:
            if not target:  # Empty annotation
                captions.append(["an image"])
                continue

            # Collect all captions for this image/sample
            image_captions: List[str] = [
                ann["caption"] for ann in target if "caption" in ann
            ]
            if image_captions:
                captions.append(image_captions)
            else:
                captions.append(["an image"])

        return captions

    def _tokenize_captions(self, captions: List[List[str]]) -> Dict[str, torch.Tensor]:
        """Tokenize concatenated captions for text encoder.

        Args:
            captions: List of lists of caption strings (one list per image)

        Returns:
            Dictionary with tokenized text features
        """
        # Concatenate captions for each image into a single string
        concatenated_captions: List[str] = [
            " ".join(caption_list) for caption_list in captions
        ]
        encoded = self.tokenizer(
            concatenated_captions, padding=True, truncation=True, return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].to(self.device),
            "attention_mask": encoded["attention_mask"].to(self.device),
        }

    def forward(
        self,
        text_input_ids: torch.Tensor,
        text_attention_mask: torch.Tensor,
        image_pixel_values: torch.Tensor,
        task: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through the model."""
        if self.model is None:
            raise RuntimeError("Model not initialized. Call setup() first.")
        return self.model(text_input_ids, text_attention_mask, image_pixel_values, task)

    def _select_task(self) -> str:
        """Select task based on the configured strategy."""
        if self.prob_samp:
            # Task selection based on probabilities
            weights = [self.i2t_prob, self.t2i_prob]
            task = random.choices(self.proxy_tasks, weights=weights, k=1)[0]
        elif self.iter_task:
            # Cycle through tasks
            task = next(self.task_iterator)
        else:
            # Use first task by default
            task = self.proxy_tasks[0]

        return task

    def on_train_epoch_start(self) -> None:
        """Called at the start of each training epoch."""
        logger.info(f"Starting epoch {self.current_epoch + 1}")

        if self.prob_samp:
            logger.info(
                f"Task probabilities - i2t: {self.i2t_prob:.3f}, t2i: {self.t2i_prob:.3f}"
            )

    def training_step(
        self, batch: Tuple[torch.Tensor, List[Dict]], batch_idx: int
    ) -> torch.Tensor:
        """Training step for one batch.

        Args:
            batch: Tuple of (images, targets) from COCO dataset
            batch_idx: Batch index

        Returns:
            Training loss
        """
        images, targets = batch

        # Extract captions from COCO annotations
        captions: List[str] = self._extract_captions_from_annotations(targets)

        # Tokenize captions
        text_features: Dict[str, torch.Tensor] = self._tokenize_captions(captions)

        # Select task
        task: str = self._select_task()
        self.current_task: str = task

        # Forward pass
        loss, pred_emb, target_emb, cl_source_emb, cl_target_emb = self.forward(
            text_input_ids=text_features["input_ids"],
            text_attention_mask=text_features["attention_mask"],
            image_pixel_values=images,
            task=task,
        )

        # Log metrics
        self.log(
            "train/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=images.shape[0],
        )

        return loss

    def validation_step(
        self, batch: Tuple[torch.Tensor, List[Dict]], batch_idx: int
    ) -> Dict[str, torch.Tensor]:
        """
        Validation step for one batch.
        Logs the loss for this batch, letting Lightning compute the epoch average.
        """
        if batch_idx == 0 and self.trainer.is_global_zero:
            print(f"[Rank {self.global_rank}] Starting validation step")

        images, targets = batch

        captions: List[str] = self._extract_captions_from_annotations(targets)
        text_features: Dict[str, torch.Tensor] = self._tokenize_captions(captions)

        for task in self.proxy_tasks:
            # Forward pass
            loss, pred_emb, target_emb, cl_source_emb, cl_target_emb = self.forward(
                text_input_ids=text_features["input_ids"],
                text_attention_mask=text_features["attention_mask"],
                image_pixel_values=images,
                task=task,
            )

            # Ensure metric is on correct device before update
            self.all_task_val_metrics[task].update(cl_source_emb, cl_target_emb)

            if task == "image2text":
                self.log(
                    "val/i2t_loss",
                    loss,
                    prog_bar=True,
                    sync_dist=True,
                    on_epoch=True,
                    batch_size=images.shape[0],
                )

            elif task == "text2image":
                self.log(
                    "val/t2i_loss",
                    loss,
                    prog_bar=True,
                    sync_dist=True,
                    on_epoch=True,
                    batch_size=images.shape[0],
                )

        return {"pred_emb": pred_emb, "target_emb": target_emb}

    def on_validation_epoch_end(self):
        for task, metric in self.all_task_val_metrics.items():
            self.log_dict(metric.compute(), prog_bar=True)
            metric.reset()

    def test_step(
        self, batch: Tuple[torch.Tensor, List[Dict]], batch_idx: int
    ) -> Dict[str, torch.Tensor]:
        images, targets = batch
        captions = self._extract_captions_from_annotations(targets)
        text_features = self._tokenize_captions(captions)

        for task in self.proxy_tasks:
            *_, cl_source_emb, cl_target_emb = self.forward(
                text_features["input_ids"],
                text_features["attention_mask"],
                images,
                task,
            )

            self.all_task_test_metrics[task].update(cl_source_emb, cl_target_emb)

        return {}

    def on_test_epoch_end(self):
        """Compute and log all Recall@K metrics for test by task."""
        for task, metric in self.all_task_test_metrics.items():
            self.log_dict(metric.compute(), prog_bar=True)
            metric.reset()

    def configure_optimizers(self):
        # Get training parameters from Trainer
        max_epochs = getattr(self.trainer, "max_epochs", 500)

        # Use estimated_stepping_batches which accounts for gradient accumulation
        # and current trainer configuration
        if hasattr(self.trainer, "estimated_stepping_batches"):
            total_steps = int(
                self.trainer.estimated_stepping_batches * self.hparams.ipe_scale
            )
        else:
            # Fallback calculation if estimated_stepping_batches not available
            estimated_batches_per_epoch = 1000  # Adjust based on your dataset
            total_steps = int(
                max_epochs * estimated_batches_per_epoch * self.hparams.ipe_scale
            )

        # Calculate warmup steps as fraction of total steps (matching original M3-JEPA)
        warmup_steps = int(self.hparams.warmup_fraction * total_steps)

        # Use text2image parameters as default (original code uses t2i params for initialization)
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.t2i_start_lr,  # Start with start_lr (usually 0)
            weight_decay=self.hparams.t2i_weight_decay,
        )

        # Create combined scheduler for both LR and weight decay
        lr_params: dict[str, float] = {
            "start_lr": self.hparams.t2i_start_lr,
            "lr": self.hparams.t2i_lr,
            "final_lr": self.hparams.t2i_final_lr,
        }

        wd_params: dict[str, float] = {
            "initial_wd": self.hparams.t2i_weight_decay,
            "final_wd": self.hparams.t2i_final_weight_decay,
        }

        combined_scheduler = M3JEPACombinedScheduler(
            optimizer, lr_params, wd_params, total_steps, warmup_steps, last_epoch=-1
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": combined_scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def predict_step(
        self,
        batch: Tuple[torch.Tensor, List[Dict]],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> Dict[str, Any]:
        """Prediction step for inference.

        Args:
            batch: Tuple of (images, targets) from COCO dataset
            batch_idx: Batch index
            dataloader_idx: Dataloader index

        Returns:
            Dictionary of predictions
        """
        images, targets = batch

        # Extract captions from COCO annotations
        captions = self._extract_captions_from_annotations(targets)

        # Tokenize captions
        text_features = self._tokenize_captions(captions)

        # Run inference for both tasks
        predictions = {"captions": captions}
        for task in self.proxy_tasks:
            _, pred_emb, target_emb, cl_source_emb, cl_target_emb = self.forward(
                text_features["input_ids"],
                text_features["attention_mask"],
                images,
                task,
            )

            predictions[task] = {
                "pred_emb": pred_emb,
                "target_emb": target_emb,
                "cl_source_emb": cl_source_emb,
                "cl_target_emb": cl_target_emb,
            }

        return predictions

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        # Remove encoder weights from the checkpoint
        if "state_dict" in checkpoint:
            # Remove encoder weights from the checkpoint, but keep LoRA parameters
            keys_to_remove = [
                k
                for k in checkpoint["state_dict"]
                if (
                    k.startswith("model.image_model.")
                    or k.startswith("model.text_model.")
                )
                and "lora" not in k.lower()
            ]
            for k in keys_to_remove:
                del checkpoint["state_dict"][k]
        # Optionally: log what you are saving
        logger.info(
            "Saved checkpoint without base encoder weights (LoRA weights retained)."
        )

    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True):
        # When loading a checkpoint, the base encoders are already loaded from source by `setup()`.
        # The checkpoint's state_dict will be missing the base encoder weights because they were
        # explicitly removed in `on_save_checkpoint`.
        # We set strict=False here to allow loading of the remaining parameters (LoRA weights,
        # predictor weights, metrics, etc.), while gracefully ignoring the base encoder weights
        # that are present in the model's architecture but absent from the checkpoint.
        super().load_state_dict(state_dict, strict=False)


class ProbabilityAdjuster:
    def __init__(self, base_prob: float, max_prob: float, min_prob: float, step: float):
        self.base_prob = base_prob
        self.max_prob = max_prob
        self.min_prob = min_prob
        self.step = step

    def update_probabilities_dec(
        self, recall_a: float, recall_b: float, current_epoch: int, total_epochs: int
    ):
        # Decay the step size over epochs
        decayed_step = self.step * (1 - current_epoch / max(total_epochs, 1))
        # Adjust probabilities based on recall
        if recall_a < recall_b:
            prob_a = max(self.min_prob, self.base_prob - decayed_step)
            prob_b = min(self.max_prob, self.base_prob + decayed_step)
        else:
            prob_a = min(self.max_prob, self.base_prob + decayed_step)
            prob_b = max(self.min_prob, self.base_prob - decayed_step)
        return prob_a, prob_b, decayed_step
