"""
Lightning module for M3-JEPA model training and evaluation.

This module implements the PyTorch Lightning wrapper for the M3-JEPA model,
handling training, validation, testing, and optimization logic.
"""

from functools import partial
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
from lightning.pytorch import LightningModule
from lightning.pytorch.utilities import rank_zero_only
from transformers import AutoTokenizer
from torchmetrics import MetricCollection

from src.models.m3_jepa.m3jepa import M3Jepa
from src.utils.metrics import EffectiveRank
from src.models.m3_jepa.text_handlers import TextModelFactory
from src.models.m3_jepa.vision_handlers import VisionModelFactory
from src.utils import RankedLogger

logger: RankedLogger = RankedLogger(__name__)


class LightningM3JEPA(LightningModule):
    """Lightning module for M3-JEPA model."""

    def __init__(
        self,
        # Encoder parameters
        vision_encoder_params: dict = {
            "name": "facebook/dinov2-small",
            "lr": 1e-5,
            "lora_layers": 3,
            "trainable_layers": None,
            "pretrained": True,
            "image_size": None,
        },
        text_encoder_params: dict = {
            "name": "microsoft/phi-1_5",
            "lr": 1e-5,
            "lora_layers": 3,
            "trainable_layers": None,
            "pretrained": True,
        },
        # Model parameters
        num_experts: int = 8,
        hidden_size: int = 512,
        k_expert: int = 2,
        dropout_rate: float = 0.1,
        predictor_type: Literal["mlp", "mmoe_mlp"] = "mmoe_mlp",
        temperature: float = 0.03,
        l2_weight: float = 1.0,
        cl_weight: float = 1.0,
        proxy_tasks: list[str] = ["text2image", "image2text"],
        predictor_optimizer: dict[
            str,
            torch.optim.Optimizer
            | Optional[partial[torch.optim.lr_scheduler.LRScheduler]],
        ] = {},
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = True  # use automatic optimization

        # Store model configuration for configure_model()
        # We merge the encoder params but can also pass them directly to M3Jepa
        self.model_config = {
            "num_experts": num_experts,
            "hidden_size": hidden_size,
            "k_expert": k_expert,
            "dropout_rate": dropout_rate,
            "predictor_type": predictor_type,
            "temperature": temperature,
            "l2_weight": l2_weight,
            "cl_weight": cl_weight,
        }

        # Initialize model as None - will be created in configure_model()
        self.model = None

        # Initialize tokenizer (lightweight)
        self.tokenizer = AutoTokenizer.from_pretrained(text_encoder_params["name"])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Task management - task-agnostic approach
        self.proxy_tasks: list[str] = proxy_tasks
        self.num_tasks: int = len(proxy_tasks)

        # Create task index mapping for internal use
        self.idx_to_task = {idx: task for idx, task in enumerate(proxy_tasks)}

        # Training state - Current task will be set by ProbabilityAdjusterCallback
        self.current_task_name = proxy_tasks[0]  # Default to first task

        # Note: Callback initialization is handled in config, not here
        logger.info(
            f"Initialized LightningM3JEPA with {len(proxy_tasks)} proxy tasks - model will be created in configure_model()"
        )

    def configure_model(self) -> None:
        """Configure the model. Called by Lightning before training/testing."""
        if self.model is None:
            logger.info("Creating M3-JEPA model with handler-based initialization...")

            v_params = self.hparams.vision_encoder_params
            t_params = self.hparams.text_encoder_params

            # 1. Instantiate handlers using factories
            image_handler = VisionModelFactory.create_handler(v_params["name"])
            text_handler = TextModelFactory.create_handler(t_params["name"])

            # 3. Load image preprocessor with optional image_size
            image_handler.load_preprocessor(
                v_params["name"], 
                image_size=v_params.get("image_size")
            )

            # 4. Instantiate M3Jepa with handlers and config
            self.model = M3Jepa(
                image_handler=image_handler,
                text_handler=text_handler,
                vision_encoder_params=v_params,
                text_encoder_params=t_params,
                **self.model_config,
            )
            
            # Log parameter statistics
            self._log_parameter_stats()
            logger.info("Model created successfully")

    def _log_parameter_stats(self) -> None:
        """Log parameter statistics to verify training setup."""
        if self.model is None:
            return
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model Parameters: Trainable={trainable_params:,d}, Total={total_params:,d}")
        
        # Identify parameter groups by component
        for name, module in self.model.named_children():
            n_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            if n_trainable > 0:
                logger.info(f"  - {name}: {n_trainable:,d} trainable params")
        
        logger.info("Model created successfully")

    def forward(
        self,
        text_input_ids: torch.Tensor,
        text_attention_mask: torch.Tensor,
        image_pixel_values: torch.Tensor,
        task: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through the model."""
        if self.model is None:
            raise RuntimeError("Model not initialized. Call configure_model() first.")
        return self.model.forward(
            text_input_ids=text_input_ids,
            text_attention_mask=text_attention_mask,
            image_pixel_values=image_pixel_values,
            task=task,
        )

    def on_train_batch_start(
        self, batch: dict[str, Any] | list[torch.Tensor, list[str]], batch_idx: int
    ) -> None:
        """Called at the start of each training batch."""
        if self.trainer.is_global_zero:
            optimizer = self.optimizers()
            
            # Handle standard/single optimizer case vs list of optimizers
            if isinstance(optimizer, list):
                if len(optimizer) > 0:
                    optimizer = optimizer[0]
                else:
                    return

            # Log LR for each parameter group
            for i, param_group in enumerate(optimizer.param_groups):
                name = param_group.get("name", f"group_{i}")
                lr = param_group["lr"]
                self.log(
                    f"lr/{name}",
                    lr,
                    on_step=True,
                    on_epoch=False,
                )

    def _ingest_batch(self, batch: dict[str, Any] | list[torch.Tensor, list[str]]):
        if isinstance(batch, dict):
            images, targets = batch["images"], batch["captions"]
            targets = [{"caption": caption} for caption in targets]

            # Handle DINOv2-style batch: images is a list of dicts with 'pixel_values'
            if (
                isinstance(images, list)
                and len(images) > 0
                and "pixel_values" in images[0]
            ):
                # Stack all pixel_values tensors
                pixel_values = [img["pixel_values"].squeeze(0) for img in images]
                images = torch.stack(pixel_values, dim=0)
            return images, targets

        elif isinstance(batch, list):
            images, targets = batch
            return images, targets
        else:
            raise TypeError(f"Unsupported batch type: {type(batch)}")

    def training_step(
        self, batch: dict[str, Any] | list[torch.Tensor, list[str]], batch_idx: int
    ) -> torch.Tensor:
        """Training step for one batch.

        Args:
            batch: Tuple of (images, targets) from dataset
            batch_idx: Batch index

        Returns:
            Training loss
        """
        images, targets = self._ingest_batch(batch)
        # Use task selected by ProbabilityAdjusterCallback
        task = self.current_task_name

        # Extract captions from COCO annotations
        captions: list[str] = self._extract_captions_from_annotations(targets)

        # Tokenize captions
        text_features: dict[str, torch.Tensor] = self._tokenize_captions(captions)

        # Forward pass
        (
            loss, 
            metrics, 
            pred_emb, 
            target_emb, 
            cl_source_emb, 
            cl_target_emb
        ) = self.forward(
            text_input_ids=text_features["input_ids"].to(self.device),
            text_attention_mask=text_features["attention_mask"].to(self.device),
            image_pixel_values=images,
            task=task,
        )

        # Log task-specific loss and components
        log_kwargs = {
            "on_step": False, 
            "on_epoch": True, 
            "sync_dist": True, 
            "batch_size": images.shape[0]
        }
        self.log(f"train/{task}_loss", loss, prog_bar=True, **log_kwargs)
        for k, v in metrics.items():
            self.log(f"train/{task}_{k}", v, **log_kwargs)

        return {
            "loss": loss,
            "task": task,
            "cl_source_emb": cl_source_emb.detach(),
            "cl_target_emb": cl_target_emb.detach(),
        }


    def validation_step(self, batch: Tuple[torch.Tensor, List[Dict]], batch_idx: int) -> List[Dict[str, str | torch.Tensor]]:
        """Validation step for one batch."""

        images, targets = self._ingest_batch(batch)

        captions: List[str] = self._extract_captions_from_annotations(targets)
        text_features: Dict[str, torch.Tensor] = self._tokenize_captions(captions)

        outputs = []
        for task in self.proxy_tasks:
            (
                loss, 
                metrics, 
                pred_local, 
                target_local, 
                cl_source_emb, 
                cl_target_emb
            ) = self.forward(
                text_input_ids=text_features["input_ids"].to(self.device),
                text_attention_mask=text_features["attention_mask"].to(self.device),
                image_pixel_values=images,
                task=task,
            )
            
            # Log val metrics
            log_kwargs = {
                "on_step": False, 
                "on_epoch": True, 
                "sync_dist": True, 
                "batch_size": images.shape[0]
            }
            self.log(f"val/{task}_loss", loss, prog_bar=True, **log_kwargs)
            for k, v in metrics.items():
                self.log(f"val/{task}_{k}", v, **log_kwargs)

            outputs.append(
                {
                    "task": task,
                    "pred_embedding": cl_source_emb.detach(),
                    "target_embedding": cl_target_emb.detach(),
                }
            )
        return outputs


    def configure_optimizers(self):
        """
        Configure optimizers and schedulers using standard PyTorch classes.
        Returns:
            [optimizer], [scheduler]
        """
        from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

        # 1. Gather parameters and scale LRs for DDP
        world_size = self.trainer.world_size
        scale_factor = world_size # Linear scaling rule
        
        vision_lr = self.hparams.vision_encoder_params["lr"] * scale_factor
        text_lr = self.hparams.text_encoder_params["lr"] * scale_factor
        
        if self.trainer.is_global_zero:
            logger.info(f"DDP LR Scaling: world_size={world_size}, scale_factor={scale_factor}")
            logger.info(f"Scaled Vision LR: {vision_lr:.2e}, Text LR: {text_lr:.2e}")

        # Note: Accessing .model inside handlers to get the underlying HuggingFace models
        vision_params = [
            p for p in self.model.image_handler.model.parameters() 
            if p.requires_grad
        ]
        text_params = [
            p for p in self.model.text_handler.model.parameters() 
            if p.requires_grad
        ]
        
        # Create sets of parameter IDs to ensure no overlap for head_params
        vision_param_ids = set(id(p) for p in vision_params)
        text_param_ids = set(id(p) for p in text_params)
        
        # M3Jepa parameters (Predictor, Projections, Embeddings)
        # We filter out any parameters that belong to the encoders to be robust
        head_params = [
            p for p in self.model.parameters()
            if p.requires_grad 
            and id(p) not in vision_param_ids 
            and id(p) not in text_param_ids
        ]

        # 2. Define Parameter Groups
        param_groups = [
            {
                "params": head_params, 
                "name": "predictor"
            },
            {
                "params": vision_params,
                "name": "vision_encoder",
                "lr": vision_lr
            },
            {
                "params": text_params,
                "name": "text_encoder",
                "lr": text_lr
            }
        ]

        # 3. Create Optimizer with scaled base LR
        opt_cfg = self.hparams.predictor_optimizer
        optimizer_partial: partial[torch.optim.Optimizer] = opt_cfg.get("optimizer", None)
        
        if optimizer_partial is None:
            raise ValueError("No optimizer provided for predictor_optimizer.")

        # Scale the base LR of the optimizer (used for predictor/heads)
        base_lr = optimizer_partial.keywords.get("lr", 1e-3)
        scaled_base_lr = base_lr * scale_factor
        optimizer_partial = partial(optimizer_partial.func, **{**optimizer_partial.keywords, "lr": scaled_base_lr})
        
        optimizer: torch.optim.Optimizer = optimizer_partial(param_groups)
        
        # 4. Create Scheduler (Standard PyTorch Composition)
        sched_cfg = opt_cfg.get("scheduler")
        if sched_cfg is None:
            return [optimizer]

        # Handle case where sched_cfg might be a partial (from hydra) or a dict
        if hasattr(sched_cfg, "keywords"):
            sched_cfg = sched_cfg.keywords
        
        warmup_steps = sched_cfg.get("warmup_steps", 0)
        warmup_start_lr = sched_cfg.get("warmup_start_lr", 1e-6)
        cosine_eta_min = sched_cfg.get("cosine_eta_min", 1e-6)
        
        # Use trainer's estimate for total steps
        total_steps = self.trainer.estimated_stepping_batches
        
        schedulers = []
        milestones = []
        
        # A. Linear Warmup
        if warmup_steps > 0:
            # Helper to calculate start factor based on the main LR (group 0)
            # We want initial LR = warmup_start_lr
            # LinearLR: lr = base_lr * (start_factor + (end_factor - start_factor) * t / total_iters)
            # At t=0: lr = base_lr * start_factor
            # So start_factor = warmup_start_lr / base_lr
            base_lr = optimizer.param_groups[0]["lr"]
            start_factor = warmup_start_lr / base_lr if base_lr > 0 else 0.001
            
            warmup_scheduler = LinearLR(
                optimizer, 
                start_factor=start_factor, 
                end_factor=1.0, 
                total_iters=warmup_steps
            )
            schedulers.append(warmup_scheduler)
            milestones.append(warmup_steps)
            
        # B. Cosine Decay
        # Decays from end of warmup until end of training
        decay_steps = max(1, total_steps - warmup_steps)
        cosine_scheduler = CosineAnnealingLR(
            optimizer, 
            T_max=decay_steps, 
            eta_min=cosine_eta_min
        )
        schedulers.append(cosine_scheduler)
        
        # C. Sequential Combination
        if len(schedulers) > 1:
            scheduler = SequentialLR(
                optimizer, 
                schedulers=schedulers, 
                milestones=milestones
            )
        else:
            scheduler = schedulers[0]

        return [optimizer], [{
            "scheduler": scheduler,
            "interval": "step",
            "frequency": 1,
        }]

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str,
        map_location: Any = None,
        hparams_file: Optional[str] = None,
        strict: bool = True,
        **kwargs,
    ) -> "LightningM3JEPA":
        """
        Custom load_from_checkpoint to handle checkpoints without 'state_dict'.
        This overrides the default LightningModule method.
        """
        if map_location is None:
            map_location = torch.device("cpu")
            
        # 1. Load the checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        
        # 2. Resolve hyperparameters
        # Use hparams from checkpoint, but allow overrides from kwargs
        hparams = checkpoint.get("hyper_parameters", {})
        hparams.update(kwargs)
        
        # 3. Instantiate the model
        model = cls(**hparams)
        
        # 4. Load weights using our custom hook
        # This handles the 'trainable_state_dict' logic
        model.on_load_checkpoint(checkpoint)
        
        return model

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Save only trainable weights (LoRA and others)."""
        full_state_dict = self.state_dict()
        trainable_keys = [
            name for name, param in self.named_parameters() if param.requires_grad
        ]
        filtered_state_dict = {
            k: v
            for k, v in full_state_dict.items()
            if any(k.startswith(tk) for tk in trainable_keys)
        }
        checkpoint["trainable_state_dict"] = filtered_state_dict
        # Remove the full state dict to avoid duplication
        if "state_dict" in checkpoint:
            del checkpoint["state_dict"]

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Reload encoders, then load trainable weights."""
        self.configure_model()  # Re-initialize encoders/model
        trainable_state_dict = checkpoint.get("trainable_state_dict", {})
        own_state = self.state_dict()
        for name, param in trainable_state_dict.items():
            if name in own_state:
                own_state[name].copy_(param)

    def _extract_captions_from_annotations(
        self, targets: List[List[dict]]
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

            try:
                # Collect all captions for this image/sample
                image_captions: List[str] = [
                    ann["caption"] for ann in target if "caption" in ann
                ]
                if image_captions:
                    captions.append(image_captions)
                else:
                    captions.append(["an image"])

            except TypeError as e:
                image_caption: List[str] = list(target.values())
                captions.append(image_caption)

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
            concatenated_captions, 
            padding='max_length', 
            max_length=128, 
            truncation=True, 
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].to(self.device),
            "attention_mask": encoded["attention_mask"].to(self.device),
        }


class LightningM3JEPADebug(LightningM3JEPA):
    """Lightning module for M3-JEPA model debugging.
    
    Inherits from LightningM3JEPA and adds intensive logging/debugging.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tasks_seen_this_epoch = set()

    def on_train_epoch_start(self) -> None:
        """Reset task coverage tracking at the start of each epoch."""
        self.tasks_seen_this_epoch.clear()

    def training_step(self, batch, batch_idx):
        """Modified training step that ensures all proxy tasks are called at least once per epoch."""
        unseen_tasks = [t for t in self.proxy_tasks if t not in self.tasks_seen_this_epoch]
        
        task = self.current_task_name
        
        # Guard: If this is the last batch and we haven't seen all tasks, force an unseen one.
        # Note: This assumes num_batches >= num_tasks.
        if self.trainer.is_last_batch and unseen_tasks:
            task = unseen_tasks[0]
            if self.current_task_name != task:
                logger.debug(f"Forcing unseen task {task} on last batch of epoch.")
        
        self.tasks_seen_this_epoch.add(task)
        self.current_task_name = task
        return super().training_step(batch, batch_idx)

    def on_after_backward(self) -> None:
        """Calculate and log the global gradient norm to debug vanishing gradients."""
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None and p.requires_grad:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        
        self.log("train/grad_norm", total_norm, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)