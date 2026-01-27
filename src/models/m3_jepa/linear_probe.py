
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from lightning.pytorch import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification import MultilabelAUROC

from src.models.m3_jepa.lightningmodule import LightningM3JEPA
from src.utils import RankedLogger

logger = RankedLogger(__name__)

class M3JepaLinearProbe(LightningModule):
    """
    Linear Probe for M3-JEPA.
    Freezes the M3-JEPA backbone and trains a linear head on top.
    """

    def __init__(
        self,
        backbone_ckpt_path: str,
        num_classes: int = 14,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        image_encoder_name: str = "google/vit-base-patch16-224", # Needed to init backbone if not in ckpt
    ):
        super().__init__()
        self.save_hyperparameters()

        # Load backbone
        logger.info(f"Loading backbone from {backbone_ckpt_path}")
        # We need to ensure the backbone is initialized correctly.
        # LightningM3JEPA.load_from_checkpoint will call on_load_checkpoint, 
        # which calls configure_model.
        self.backbone = LightningM3JEPA.load_from_checkpoint(
            backbone_ckpt_path,
            image_encoder_name=image_encoder_name, # Override if needed, or rely on hparams in ckpt
            strict=False # In case of minor mismatches
        )
        self.backbone.eval()
        self.backbone.freeze()

        # Determine embedding dimension
        # We can try to infer it by passing a dummy input or checking config
        # For ViT-base, it's 768. For DINOv2-small, 384.
        # Let's try to get it from the model config or a dummy pass.
        
        # We'll do a dummy pass in setup() or just assume standard dims based on name?
        # Better to do it dynamically.
        self.head = None # Initialized in setup() or forward() lazily?
        # Lightning requires parameters to be registered in __init__ for optimizer to find them easily 
        # if we use standard configure_optimizers.
        # But we can't run forward in __init__ easily (device issues).
        
        # Let's infer from image_encoder_name
        if "small" in image_encoder_name or "vits" in image_encoder_name:
            embed_dim = 384
        elif "base" in image_encoder_name or "vitb" in image_encoder_name:
            embed_dim = 768
        elif "large" in image_encoder_name or "vitl" in image_encoder_name:
            embed_dim = 1024
        elif "huge" in image_encoder_name or "vith" in image_encoder_name:
            embed_dim = 1280
        else:
            # Fallback or error
            logger.warning(f"Could not infer embedding dim from {image_encoder_name}, assuming 768 (ViT-Base)")
            embed_dim = 768
            
        self.head = nn.Linear(embed_dim, num_classes)
        
        # Loss and Metrics
        self.criterion = nn.BCEWithLogitsLoss()
        self.train_auroc = MultilabelAUROC(num_labels=num_classes, average="macro")
        self.val_auroc = MultilabelAUROC(num_labels=num_classes, average="macro")
        self.test_auroc = MultilabelAUROC(num_labels=num_classes, average="macro")
        
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        
        self.val_auroc_best = MaxMetric()

        # CheXpert specific: Track the 5 competition classes separately for comparable baselines
        # Indices based on src/data/chexpert/datamodule.py list order:
        # [2: Cardiomegaly, 5: Edema, 6: Consolidation, 8: Atelectasis, 10: Pleural Effusion]
        if num_classes == 14:
            self.competition_indices = [2, 5, 6, 8, 10]
            self.val_auroc_competition = MultilabelAUROC(num_labels=5, average="macro")
            self.test_auroc_competition = MultilabelAUROC(num_labels=5, average="macro")
        else:
            self.competition_indices = None
    
    def on_fit_start(self):
        self.backbone.model.image_handler.model.eval()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Get embeddings from backbone
        # LightningM3JEPA.forward expects text inputs too, but we only need image embeddings.
        # We can access the underlying M3Jepa model's image_handler directly?
        # Or use the forward method with dummy text?
        
        # LightningM3JEPA.forward signature:
        # forward(text_input_ids, text_attention_mask, image_pixel_values, task)
        # It returns (loss, text_emb, image_emb, ...) depending on task.
        
        # We should access the vision encoder directly to avoid overhead.
        # self.backbone.model is M3Jepa.
        # M3Jepa has image_handler.
        
        # Ensure backbone is in eval mode
        self.backbone.eval()
        
        with torch.no_grad():
            # M3Jepa.image_handler.process_image was used in dataloader.
            # Here we have tensors.
            # We need to get embeddings.
            # M3Jepa.image_handler.model is the ViT/ResNet.
            # M3Jepa.image_handler.get_embedding(output)
            
            # Let's look at M3Jepa class? No, we have VisionModelHandler.
            handler = self.backbone.model.image_handler
            
            # We need to run the model.
            # handler.model(images)
            outputs = handler.model(pixel_values=images)
            embeddings = handler.get_embedding(outputs)
            
            # Embeddings might be (B, Seq, Dim) or (B, Dim).
            # For ViT, get_embedding returns (B, Seq, Dim) usually (last hidden state).
            # We need a single vector per image. CLS token or Mean pooling.
            
            if len(embeddings.shape) == 3:
                # Align pooling with baseline (CheXpertViTClassifier)
                if "vit" in self.hparams.image_encoder_name.lower():
                    # For ViT, index 0 is [CLS] token
                    embeddings = embeddings[:, 0]
                else:
                    # Global Average Pooling for ResNets / Feature Maps
                    embeddings = embeddings.mean(dim=1)
                
        logits = self.head(embeddings)
        return logits

    def training_step(self, batch, batch_idx):
        images = batch["images"]
        labels = batch["labels"] # (B, NumClasses)
        
        logits = self(images)
        loss = self.criterion(logits, labels)
        
        self.train_loss(loss)
        self.train_auroc(logits, labels.long())
        
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train/auroc", self.train_auroc, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        
        return loss

    def validation_step(self, batch, batch_idx):
        images = batch["images"]
        labels = batch["labels"]
        
        logits = self(images)
        loss = self.criterion(logits, labels)
        
        self.val_loss(loss)
        self.val_auroc(logits, labels.long())
        
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val/auroc", self.val_auroc, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        if self.competition_indices is not None:
            # Extract only the competition logits/targets
            comp_logits = logits[:, self.competition_indices]
            comp_targets = labels[:, self.competition_indices]
            self.val_auroc_competition(comp_logits, comp_targets.long())
            self.log("val/auroc_competition", self.val_auroc_competition, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

    def on_validation_epoch_end(self):
        auroc = self.val_auroc.compute()
        self.val_auroc_best(auroc)
        self.log("val/auroc_best", self.val_auroc_best.compute(), prog_bar=True, sync_dist=True)

    def test_step(self, batch, batch_idx):
        images = batch["images"]
        labels = batch["labels"]
        
        logits = self(images)
        loss = self.criterion(logits, labels)
        
        self.test_loss(loss)
        self.test_auroc(logits, labels.long())
        
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("test/auroc", self.test_auroc, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        if self.competition_indices is not None:
            comp_logits = logits[:, self.competition_indices]
            comp_targets = labels[:, self.competition_indices]
            self.test_auroc_competition(comp_logits, comp_targets.long())
            self.log("test/auroc_competition", self.test_auroc_competition, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.head.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs)
        return [optimizer], [scheduler]
