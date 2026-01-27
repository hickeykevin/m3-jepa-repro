import torch
import torch.nn.functional as F
import lightning.pytorch as pl
from typing import Dict, Any, Optional
from src.utils.metrics import EffectiveRank

class CollapseMonitoringCallback(pl.Callback):
    """
    Callback to monitor for representation collapse in multi-modal JEPA models.
    Logs Effective Rank (eRank), embedding standard deviation, and average pairwise cosine similarity.
    """

    def __init__(self):
        super().__init__()
        # Metrics for training (accumulated over epoch)
        self.train_text_erank = EffectiveRank()
        self.train_image_erank = EffectiveRank()
        
        # Metrics for validation (accumulated over epoch)
        self.val_text_erank = EffectiveRank()
        self.val_image_erank = EffectiveRank()

    def on_fit_start(self, trainer, pl_module):
        """Ensure metrics are on the correct device."""
        self.train_text_erank.to(pl_module.device)
        self.train_image_erank.to(pl_module.device)
        self.val_text_erank.to(pl_module.device)
        self.val_image_erank.to(pl_module.device)

    def _get_stats(self, x: torch.Tensor) -> Dict[str, float]:
        """Compute basic stats for a batch of embeddings."""
        if x.numel() == 0:
            return {}
        
        # Standard deviation (average across dimensions)
        std = x.std(dim=0).mean().item()
        
        # Norm
        norm = torch.norm(x, p=2, dim=1).mean().item()
        
        # Pairwise Cosine Similarity
        # x: [B, D]
        if x.size(0) > 1:
            x_norm = F.normalize(x, dim=1)
            sim_matrix = torch.matmul(x_norm, x_norm.t())
            # Mask out diagonal
            mask = torch.eye(x.size(0), device=x.device).bool()
            avg_sim = sim_matrix[~mask].mean().item()
        else:
            avg_sim = 1.0
            
        return {"std": std, "norm": norm, "cos_sim": avg_sim}

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not isinstance(outputs, dict) or "cl_target_emb" not in outputs:
            return

        task = outputs["task"]
        target_emb = outputs["cl_target_emb"].detach()
        
        # Determine which encoder we are monitoring based on the task target
        if task == "text2image":
            # Target is the image encoder
            self.train_image_erank.update(target_emb)
            modality = "image"
        else: # image2text
            # Target is the text encoder
            self.train_text_erank.update(target_emb)
            modality = "text"

        # Log batch-level encoder statistics
        stats = self._get_stats(target_emb)
        log_kwargs = {"on_step": True, "on_epoch": False, "prog_bar": False, "sync_dist": True}
        
        for k, v in stats.items():
            pl_module.log(f"collapse/train/{modality}_{k}", v, **log_kwargs)

    def on_train_epoch_end(self, trainer, pl_module):
        # Log and reset encoder eRank
        text_erank = self.train_text_erank.compute()
        image_erank = self.train_image_erank.compute()
        
        pl_module.log("collapse/train/text_erank", text_erank, on_epoch=True, sync_dist=True, prog_bar=True)
        pl_module.log("collapse/train/image_erank", image_erank, on_epoch=True, sync_dist=True, prog_bar=True)
        
        self.train_text_erank.reset()
        self.train_image_erank.reset()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not isinstance(outputs, list):
            return

        for out in outputs:
            task = out["task"]
            target_emb = out["target_embedding"].detach()
            
            # Update Encoder eRank based on task target
            if task == "text2image":
                self.val_image_erank.update(target_emb)
                modality = "image"
            else: # image2text
                self.val_text_erank.update(target_emb)
                modality = "text"
                
            # Log batch-level encoder statistics
            stats = self._get_stats(target_emb)
            log_kwargs = {"on_step": False, "on_epoch": True, "sync_dist": True}
            
            for k, v in stats.items():
                pl_module.log(f"collapse/val/{modality}_{k}", v, **log_kwargs)

    def on_validation_epoch_end(self, trainer, pl_module):
        # Log and reset encoder eRank
        text_erank = self.val_text_erank.compute()
        image_erank = self.val_image_erank.compute()
        
        pl_module.log("collapse/val/text_erank", text_erank, on_epoch=True, sync_dist=True, prog_bar=True)
        pl_module.log("collapse/val/image_erank", image_erank, on_epoch=True, sync_dist=True, prog_bar=True)
        
        self.val_text_erank.reset()
        self.val_image_erank.reset()
