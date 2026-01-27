
"""
Lightning module for M3-JEPA model debugging.
This module implements the PyTorch Lightning wrapper for the M3-JEPA model,
specifically for debugging loss collapse issues.

DDP Safety Note:
- We use RankedLogger for rank 0 logging.
- We ensure logging uses sync_dist=True.
- We recommend using 'ddp_find_unused_parameters_true' strategy in Trainer
  because M3-JEPA is a multi-task model where some parameters (like task-specific
  embeddings) may be unused in a given batch.
"""

from functools import partial
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
from lightning.pytorch import LightningModule
from lightning.pytorch.utilities import rank_zero_only
from transformers import AutoTokenizer

from src.models.m3_jepa.m3jepa import M3Jepa
from src.utils.metrics import EffectiveRank
from src.models.m3_jepa.text_handlers import TextModelFactory
from src.models.m3_jepa.vision_handlers import VisionModelFactory
from src.utils import RankedLogger

logger: RankedLogger = RankedLogger(__name__)


class LightningM3JEPADebug(LightningModule):
    """Lightning module for M3-JEPA model debugging."""

    def __init__(
        self,
        # Encoder parameters
        vision_encoder_params: dict = {
            "name": "facebook/dinov2-small",
            "lr": 1e-4,
            "lora_layers": 3,
            "trainable_layers": None,
            "pretrained": True,
            "image_size": None,
        },
        text_encoder_params: dict = {
            "name": "microsoft/phi-1_5",
            "lr": 1e-4,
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
        use_manual_gradient_clip: bool = False,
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

        # Metrics
        self.val_erank = EffectiveRank()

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

        logger.info(
            f"Initialized LightningM3JEPADebug with {len(proxy_tasks)} proxy tasks"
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
            
            # Log parameter statistics to verify training setup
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
                    # rank_zero_only is implied for non-sync metrics usually, 
                    # but good to rely on standard lightning logging behavior for LRs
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
        """Training step for one batch."""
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
        # Critically: sync_dist=True ensures proper metric averaging in DDP
        log_kwargs = {
            "on_step": False, 
            "on_epoch": True, 
            "sync_dist": True, 
            "batch_size": images.shape[0]
        }
        self.log("train/loss", loss, prog_bar=True, **log_kwargs)
        self.log(f"train/{task}_loss", loss, **log_kwargs)
        for k, v in metrics.items():
            self.log(f"train/{task}_{k}", v, **log_kwargs)

        return {
            "loss": loss,
            "task": task,
            "cl_source_emb": cl_source_emb.detach(),
            "cl_target_emb": cl_target_emb.detach(),
        }

    def on_after_backward(self) -> None:
        """Calculate and log the global gradient norm to debug vanishing gradients."""
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None and p.requires_grad:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        
        self.log("train/grad_norm", total_norm, on_step=True, on_epoch=False, prog_bar=True)
        
        # Immediate console feedback for overfitting
        if self.global_step % 10 == 0:
            print(f"[@Step {self.global_step}] Task: {self.current_task_name} | Grad Norm: {total_norm:.4f} | Loss: {self.trainer.callback_metrics.get('train/loss', 0.0):.4f}")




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

            # Store embeddings for spectral analysis (only for image2text by default to save memory)
            if task == "image2text":
                self.val_erank.update(cl_target_emb)

            outputs.append(
                {
                    "task": task,
                    "pred_embedding": cl_source_emb.detach(),
                    "target_embedding": cl_target_emb.detach(),
                }
            )
        return outputs

    def on_validation_epoch_end(self) -> None:
        """Log Effective Rank (eRank) at the end of validation.
        
        The EffectiveRank metric already handles DDP synchronization via dist_reduce_fx='cat'.
        """
        self.log("val/erank", self.val_erank, sync_dist=True, prog_bar=True)
    
    def configure_optimizers(self):
        """Configure optimizers and schedulers."""
        from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

        # 1. Gather parameters from all components, excluding empty generators
        vision_params = [
            p for p in self.model.image_handler.model.parameters() 
            if p.requires_grad
        ]
        text_params = [
            p for p in self.model.text_handler.model.parameters() 
            if p.requires_grad
        ]
        
        vision_param_ids = set(id(p) for p in vision_params)
        text_param_ids = set(id(p) for p in text_params)
        
        head_params = [
            p for p in self.model.parameters()
            if p.requires_grad 
            and id(p) not in vision_param_ids 
            and id(p) not in text_param_ids
        ]

        # 2. Define Parameter Groups
        # Only add groups if they have parameters
        param_groups = []
        
        if head_params:
            param_groups.append({
                "params": head_params, 
                "name": "predictor"
            })
            
        if vision_params:
            param_groups.append({
                "params": vision_params,
                "name": "vision_encoder",
                "lr": self.hparams.vision_encoder_params["lr"]
            })
            
        if text_params:
            param_groups.append({
                "params": text_params,
                "name": "text_encoder",
                "lr": self.hparams.text_encoder_params["lr"]
            })

        # 3. Create Optimizer
        opt_cfg = self.hparams.predictor_optimizer
        optimizer_partial: partial[torch.optim.Optimizer] = opt_cfg.get("optimizer", None)
        
        if optimizer_partial is None:
            raise ValueError("No optimizer provided for predictor_optimizer.")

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
        
        if warmup_steps > 0:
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
            
        decay_steps = max(1, total_steps - warmup_steps)
        cosine_scheduler = CosineAnnealingLR(
            optimizer, 
            T_max=decay_steps, 
            eta_min=cosine_eta_min
        )
        schedulers.append(cosine_scheduler)
        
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
    ) -> "LightningM3JEPADebug":
        """Custom load_from_checkpoint."""
        if map_location is None:
            map_location = torch.device("cpu")
            
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        hparams = checkpoint.get("hyper_parameters", {})
        hparams.update(kwargs)
        model = cls(**hparams)
        model.on_load_checkpoint(checkpoint)
        return model

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Save only trainable weights."""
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
        if "state_dict" in checkpoint:
            del checkpoint["state_dict"]

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Reload encoders, then load trainable weights."""
        self.configure_model()
        trainable_state_dict = checkpoint.get("trainable_state_dict", {})
        own_state = self.state_dict()
        for name, param in trainable_state_dict.items():
            if name in own_state:
                own_state[name].copy_(param)

    def _extract_captions_from_annotations(
        self, targets: List[List[dict]]
    ) -> List[List[str]]:
        """Extract all captions for each image/sample from COCO annotation targets."""
        captions: List[List[str]] = []

        for target in targets:
            if not target:
                captions.append(["an image"])
                continue

            try:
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
        """Tokenize concatenated captions for text encoder."""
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
