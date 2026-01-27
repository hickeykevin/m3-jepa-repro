
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple, Literal
import numpy as np

from torchmetrics import MeanMetric, MetricCollection
from src.models.m3_jepa.lightningmodule import LightningM3JEPA
from src.models.m3_jepa.m3jepa import M3Jepa, loss_fn_1, symmetric_contrastive_loss
from src.utils import RankedLogger

logger = RankedLogger(__name__)

class MaskedM3Jepa(M3Jepa):
    """
    Extensions to M3-JEPA to support masked target prediction for text-to-image task,
    while maintaining original behavior for other tasks like image2text.
    """
    
    def forward(
        self,
        text_input_ids: torch.Tensor,
        text_attention_mask: torch.Tensor,
        image_pixel_values: torch.Tensor | dict[str, torch.Tensor],
        task: str,
        mask_indices: Optional[torch.Tensor] = None, # [Batch, NumMaskedPatches]
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        
        if self.image_handler.model is None or self.text_handler.model is None:
            raise RuntimeError("Encoders not loaded.")

        # Get raw model outputs
        text_output = self.text_handler.model(
            input_ids=text_input_ids, attention_mask=text_attention_mask
        )
        image_output = self.image_handler.model.forward(pixel_values=image_pixel_values)

        text_embedding = self.text_handler.get_embedding(text_output)
        image_embedding = self.image_handler.get_embedding(image_output)

        # Use masked logic ONLY for text2image when mask_indices are provided
        if task == "text2image" and mask_indices is not None:
            return self._text2image_forward_masked(text_embedding, image_embedding, mask_indices)
        
        # Otherwise, use the ORIGINAL task implementation from the base M3Jepa class
        return self.task_map[task](text_embedding, image_embedding)

    def _text2image_forward_masked(
        self, 
        text_embedding: torch.Tensor, 
        image_embedding: torch.Tensor,
        mask_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for masked text-to-image task.
        Predicts only the features at coordinates specified by mask_indices.
        """
        batch_size = text_embedding.shape[0]
        
        # 1. Add task-specific positioning to text context
        t2i_embedding = self.text_to_image_embedding.expand(
            text_embedding.shape[0], text_embedding.shape[1], -1
        )
        text_context = text_embedding + t2i_embedding

        # 2. Prediction: Map Text -> Specfic Image Patches
        # Extract queries for masked indices
        all_queries = self.predictor.image_queries.expand(batch_size, -1, -1)
        target_queries = torch.gather(
            all_queries, 
            1, 
            mask_indices.unsqueeze(-1).expand(-1, -1, all_queries.shape[-1])
        )
        
        # Apply predictor core
        x = self.predictor.text_embed(text_context)
        
        # Cross-Attention: Target queries learn from Text context
        attn_out, _ = self.predictor.cross_attn(target_queries, x, x)
        x_pred = self.predictor.cross_norm(attn_out + target_queries)
        x_pred = F.gelu(x_pred)
        
        # Apply task embeddings for MoE
        l2_task_emb = self.predictor.l2_task_embedding.expand(x_pred.shape[0], x_pred.shape[1], -1)
        
        # Run through experts
        pred_l2_hidden = self.predictor._forward_moe(x_pred + l2_task_emb)
        pred_l2_hidden = self.predictor.l2_norm(pred_l2_hidden)
        pred_l2_hidden = F.gelu(pred_l2_hidden) + (x_pred + l2_task_emb)
        
        # Final projection to vision space
        pred_image_patches = self.predictor.text_to_image(pred_l2_hidden)
        
        # 3. Ground truth targets
        target_patches = torch.gather(
            image_embedding,
            1,
            mask_indices.unsqueeze(-1).expand(-1, -1, image_embedding.shape[-1])
        ).detach()

        # 4. Predictor-based contrastive grounding
        # We route the contrastive signal through the predictor to force experts to be semantic
        cl_task_emb = self.predictor.cl_task_embedding.expand(x_pred.shape[0], x_pred.shape[1], -1)
        pred_cl_hidden = self.predictor._forward_moe(x_pred + cl_task_emb)
        pred_cl_hidden = self.predictor.cl_norm(pred_cl_hidden)
        pred_cl_hidden = F.gelu(pred_cl_hidden) + (x_pred + cl_task_emb)
        
        # Final projection to contrastive space
        cl_text_emb = self.predictor.cl_text_to_image(pred_cl_hidden)
        # The predictor output is a spatial sequence (patches), so we mean pool it
        cl_text_emb_pooled = cl_text_emb.mean(dim=1)
        
        # Target is the raw ViT output which DOES have a specialized CLS token at index 0
        cl_image_emb_pooled = self.cl_image_emb(image_embedding)[:, 0, :]

        # 5. Loss calculation (L2 on patches, CL on global)
        l2_loss = loss_fn_1(pred_image_patches, target_patches)
        reg_loss = symmetric_contrastive_loss(cl_text_emb_pooled, cl_image_emb_pooled, self.temperature)
        
        metrics = {
            "l2_loss": l2_loss.detach(),
            "contrastive_loss": reg_loss.detach(),
            "num_masked_patches": torch.tensor(mask_indices.shape[1], device=mask_indices.device).float()
        }
        
        total_loss = self.cl_weight * reg_loss + self.l2_weight * l2_loss
        
        return (
            self.task_weights["text2image"] * total_loss,
            metrics,
            pred_image_patches,
            target_patches,
            cl_text_emb_pooled,
            cl_image_emb_pooled,
        )

class LightningMaskedM3JEPA(LightningM3JEPA):
    """
    Masked version of the M3-JEPA Lightning Module.
    Handles 'text2image' with masking and 'image2text' with original logic.
    """
    
    def __init__(self, mask_ratio: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.save_hyperparameters()
        self.mask_ratio = mask_ratio

        # Initialize TorchMetrics for epoch-level accumulation
        self.train_loss_metrics = nn.ModuleDict()
        self.val_loss_metrics = nn.ModuleDict()

        for task in self.proxy_tasks:
            # Training metrics
            tm = {
                "loss": MeanMetric(),
                "l2_loss": MeanMetric(),
                "contrastive_loss": MeanMetric(),
                "src_std": MeanMetric(),
                "tgt_std": MeanMetric(),
            }
            if task == "text2image":
                tm["num_masked_patches"] = MeanMetric()
            self.train_loss_metrics[task] = MetricCollection(tm)

            # Validation metrics
            vm = {
                "loss": MeanMetric(),
                "l2_loss": MeanMetric(),
                "contrastive_loss": MeanMetric(),
            }
            self.val_loss_metrics[task] = MetricCollection(vm)

        # Gradient norm metrics
        self.grad_norm_metrics = nn.ModuleDict({
            name: MeanMetric() for name in ["predictor", "vision_encoder", "text_encoder", "unknown"]
        })

    def configure_model(self) -> None:
        """Instantiate the Masked version of the model."""
        if self.model is None:
            from src.models.m3_jepa.vision_handlers import VisionModelFactory
            from src.models.m3_jepa.text_handlers import TextModelFactory
            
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
            
            # 4. Instantiate MaskedM3Jepa with handlers and config
            self.model = MaskedM3Jepa(
                image_handler=image_handler,
                text_handler=text_handler,
                vision_encoder_params=v_params,
                text_encoder_params=t_params,
                **self.model_config,
            )
            logger.info("MaskedM3Jepa model created successfully")

    def _get_block_mask(self, batch_size: int, grid_size: int) -> torch.Tensor:
        """
        Generate random block masks for each image in the batch.
        """
        min_block_size = grid_size // 4
        max_block_size = grid_size // 2
        num_blocks = 4
        
        all_mask_indices = []
        for _ in range(batch_size):
            mask = torch.zeros((grid_size, grid_size), dtype=torch.bool)
            for _ in range(num_blocks):
                bh = np.random.randint(min_block_size, max_block_size + 1)
                bw = np.random.randint(min_block_size, max_block_size + 1)
                
                # Starting positions
                y = np.random.randint(0, grid_size - bh + 1)
                x = np.random.randint(0, grid_size - bw + 1)
                
                mask[y:y+bh, x:x+bw] = True
            
            indices = torch.where(mask.flatten())[0]
            if len(indices) == 0: # Sanity fallback
                 indices = torch.tensor([0])
            all_mask_indices.append(indices)
            
        max_len = max(len(idx) for idx in all_mask_indices)
        padded_indices = []
        for idx in all_mask_indices:
            if len(idx) < max_len:
                pad = idx[-1].repeat(max_len - len(idx))
                idx = torch.cat([idx, pad])
            padded_indices.append(idx)
            
        return torch.stack(padded_indices).to(self.device)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        images, targets = self._ingest_batch(batch)
        task = self.current_task_name
        
        captions: list[str] = self._extract_captions_from_annotations(targets)
        text_features: dict[str, torch.Tensor] = self._tokenize_captions(captions)
        
        mask_indices = None
        if task == "text2image":
            # Detect grid size dynamically from vision encoder
            conf = self.model.image_handler.model.config
            num_patches = getattr(conf, "num_patches", 196) 
            grid_size = int(np.sqrt(num_patches))
            mask_indices = self._get_block_mask(images.shape[0], grid_size)
            
        # Forward pass (MaskedM3Jepa handles branching between original and masked logic)
        loss, metrics, _, _, cl_src, cl_tgt = self.model.forward(
            text_input_ids=text_features["input_ids"].to(self.device),
            text_attention_mask=text_features["attention_mask"].to(self.device),
            image_pixel_values=images,
            task=task,
            mask_indices=mask_indices
        )

        # Update metrics for accumulation
        metric_updates = {
            "loss": loss.detach(),
            "l2_loss": metrics["l2_loss"],
            "contrastive_loss": metrics["contrastive_loss"],
            "src_std": cl_src.std(dim=0).mean().detach(),
            "tgt_std": cl_tgt.std(dim=0).mean().detach(),
        }
        if task == "text2image" and "num_masked_patches" in metrics:
            metric_updates["num_masked_patches"] = metrics["num_masked_patches"]
            
        for k, v in metric_updates.items():
            if k in self.train_loss_metrics[task]:
                self.train_loss_metrics[task][k].update(v)

        return {
            "loss": loss,
            "task": task,
            "cl_source_emb": cl_src.detach(),
            "cl_target_emb": cl_tgt.detach(),
        }

    def on_before_optimizer_step(self, optimizer):
        # Diagnostic: Accumulate gradient norms
        for group in optimizer.param_groups:
            name = group.get("name", "unknown")
            norms = []
            for p in group["params"]:
                if p.grad is not None:
                    norms.append(p.grad.detach().norm(2))
            if norms:
                avg_norm = torch.stack(norms).mean()
                if name in self.grad_norm_metrics:
                    self.grad_norm_metrics[name].update(avg_norm)

    def validation_step(self, batch: Any, batch_idx: int) -> List[Dict]:
        images, targets = self._ingest_batch(batch)
        captions: List[str] = self._extract_captions_from_annotations(targets)
        text_features: Dict[str, torch.Tensor] = self._tokenize_captions(captions)

        outputs = []
        for task in self.proxy_tasks:
            mask_indices = None
            if task == "text2image":
                conf = self.model.image_handler.model.config
                num_patches = getattr(conf, "num_patches", 196)
                grid_size = int(np.sqrt(num_patches))
                mask_indices = self._get_block_mask(images.shape[0], grid_size)

            loss, metrics, pred_local, target_local, cl_src, cl_tgt = self.model.forward(
                text_input_ids=text_features["input_ids"].to(self.device),
                text_attention_mask=text_features["attention_mask"].to(self.device),
                image_pixel_values=images,
                task=task,
                mask_indices=mask_indices
            )
            
            # Update metrics for accumulation
            metric_updates = {
                "loss": loss.detach(),
                "l2_loss": metrics["l2_loss"],
                "contrastive_loss": metrics["contrastive_loss"],
            }
            for k, v in metric_updates.items():
                if k in self.val_loss_metrics[task]:
                    self.val_loss_metrics[task][k].update(v)

            # Update eRank (Original Diagnostic)
            if task == "image2text":
                self.val_erank.update(cl_tgt)

            outputs.append({
                "task": task,
                "pred_embedding": cl_src.detach(),
                "target_embedding": cl_tgt.detach(),
            })
        return outputs

    def on_train_epoch_end(self):
        """Log accumulated training metrics at epoch end."""
        for task in self.proxy_tasks:
            metric_results = self.train_loss_metrics[task].compute()
            for metric_name, val in metric_results.items():
                if metric_name == "loss":
                    self.log(f"train/{task}_loss", val, prog_bar=True, sync_dist=True)
                elif metric_name in ["src_std", "tgt_std"]:
                    self.log(f"diag/{task}_{metric_name}", val, sync_dist=True)
                else:
                    self.log(f"train/{task}_{metric_name}", val, sync_dist=True)
            self.train_loss_metrics[task].reset()
        
        # Log gradient norms
        for name, metric in self.grad_norm_metrics.items():
            if metric.weight > 0:
                val = metric.compute()
                self.log(f"grad/norm_{name}", val, sync_dist=True)
                metric.reset()

    def on_validation_epoch_end(self):
        """Log accumulated validation metrics at epoch end."""
        # Call super to log val/erank
        super().on_validation_epoch_end()
        
        for task in self.proxy_tasks:
            metric_results = self.val_loss_metrics[task].compute()
            for metric_name, val in metric_results.items():
                if metric_name == "loss":
                    self.log(f"val/{task}_loss", val, prog_bar=True, sync_dist=True)
                else:
                    self.log(f"val/{task}_{metric_name}", val, sync_dist=True)
            self.val_loss_metrics[task].reset()
