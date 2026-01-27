from typing import Any, Dict, Optional, Tuple

import lightning.pytorch as pl
import torch
import torch.nn as nn
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification import MultilabelAUROC

from src.models.m3_jepa.vision_handlers import VisionModelFactory
from src.utils import RankedLogger

logger = RankedLogger(__name__)


class CheXpertViTClassifier(pl.LightningModule):
    """
    Baseline classifier for CheXpert using a Vision Transformer.
    Supports both Linear Probing (frozen encoder) and Fine-Tuning.
    """

    def __init__(
        self,
        image_encoder_name: str = "google/vit-base-patch16-224",
        num_classes: int = 14,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        freeze_encoder: bool = True,
        finetune_last_n_layers: Optional[int] = None,
    ):
        super().__init__()
        self.save_hyperparameters()

        # 1. Load Vision Handler (Backbone)
        self.vision_handler = VisionModelFactory.create_handler(image_encoder_name)
        self.vision_handler.load_model(image_encoder_name)
        self.encoder = self.vision_handler.model

        # 2. Configure Encoder Freezing/Unfreezing
        self._configure_encoder_training(freeze_encoder, finetune_last_n_layers)

        # 3. Determine Hidden Dimension
        # Try to infer hidden size from config, fallback to 768 (ViT-Base) if usually missing
        if hasattr(self.encoder, "config") and hasattr(self.encoder.config, "hidden_size"):
            self.hidden_dim = self.encoder.config.hidden_size
        else:
            self.hidden_dim = 768 
            logger.warning(f"Could not infer hidden_dim from config. Defaulting to {self.hidden_dim}.")

        # 4. Classifier Head
        self.classifier = nn.Linear(self.hidden_dim, num_classes)

        # 5. Loss & Metrics
        self.criterion = nn.BCEWithLogitsLoss()
        self._init_metrics(num_classes)

    def _init_metrics(self, num_classes):
        self.train_auroc = MultilabelAUROC(num_labels=num_classes, average="macro")
        self.val_auroc = MultilabelAUROC(num_labels=num_classes, average="macro")
        self.test_auroc = MultilabelAUROC(num_labels=num_classes, average="macro")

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

    def _configure_encoder_training(self, freeze_encoder: bool, finetune_last_n_layers: Optional[int]):
        # Start by freezing everything (standard for Linear Probe)
        for param in self.encoder.parameters():
            param.requires_grad = False
            
        if freeze_encoder:
            logger.info("Encoder is frozen. Performing Linear Probing.")
            return

        if finetune_last_n_layers is not None and finetune_last_n_layers > 0:
            self._unfreeze_last_n_layers(finetune_last_n_layers)
        else:
            logger.info("Unfreezing encoder for full fine-tuning.")
            for param in self.encoder.parameters():
                param.requires_grad = True

    def _unfreeze_last_n_layers(self, n_layers: int):
        logger.info(f"Partial Fine-tuning: Unfreezing last {n_layers} layers.")
        
        # Check standard ViT structure (google/vit)
        if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            layers = self.encoder.encoder.layer
            total_layers = len(layers)
            
            # Unfreeze last N blocks
            start_idx = max(0, total_layers - n_layers)
            for i in range(start_idx, total_layers):
                for param in layers[i].parameters():
                    param.requires_grad = True
                    
            # Unfreeze final LayerNorm if present
            if hasattr(self.encoder.model, "layernorm"):
                 for param in self.encoder.model.layernorm.parameters():
                     param.requires_grad = True
        else:
            logger.warning("Could not locate ViT layer structure. Unfreezing full encoder instead.")
            for param in self.encoder.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pass through Vision Handler's model
        # Note: input x is expected to be already preprocessed by the datamodule
        # The datamodule uses `vision_handler.process_image` which calls the HuggingFace processor.
        
        outputs = self.encoder(pixel_values=x)
        
        # Extract Embeddings
        # VisionHandler.get_embedding returns:
        # - ViT: (B, Seq, Dim) - full sequence including CLS and patches
        # - ResNet: (B, Seq, Dim) - flattened spatial map
        emb = self.vision_handler.get_embedding(outputs)

        # Pooling Strategy
        if "vit" in self.hparams.image_encoder_name.lower():
            # For ViT, index 0 is [CLS] token
            features = emb[:, 0]
        else:
            # Global Average Pooling for ResNets / Feature Maps
            features = emb.mean(dim=1)

        # Classification
        logits = self.classifier(features)
        return logits

    def model_step(self, batch: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = batch["images"]
        y = batch["labels"] # Shape: (B, Num_Classes)
        
        logits = self(x)
        loss = self.criterion(logits, y)
        preds = torch.sigmoid(logits)
        
        return loss, preds, y

    def training_step(self, batch: Any, batch_idx: int):
        loss, preds, targets = self.model_step(batch)

        # Update metrics
        self.train_auroc(preds, targets.long())

        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train/auroc", self.train_auroc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Any, batch_idx: int):
        loss, preds, targets = self.model_step(batch)

        self.val_loss(loss)
        self.val_auroc(preds, targets.long())

        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/auroc", self.val_auroc, on_step=False, on_epoch=True, prog_bar=True)
        
        if self.competition_indices is not None:
            # Extract only the competition logits/targets
            comp_preds = preds[:, self.competition_indices]
            comp_targets = targets[:, self.competition_indices]
            self.val_auroc_competition(comp_preds, comp_targets.long())
            self.log("val/auroc_competition", self.val_auroc_competition, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        auroc = self.val_auroc.compute()
        self.val_auroc_best(auroc)
        self.log("val/auroc_best", self.val_auroc_best.compute(), prog_bar=True, sync_dist=True)

    def test_step(self, batch: Any, batch_idx: int):
        loss, preds, targets = self.model_step(batch)

        self.test_loss(loss)
        self.test_auroc(preds, targets.long())

        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/auroc", self.test_auroc, on_step=False, on_epoch=True, prog_bar=True)

        if self.competition_indices is not None:
             comp_preds = preds[:, self.competition_indices]
             comp_targets = targets[:, self.competition_indices]
             self.test_auroc_competition(comp_preds, comp_targets.long())
             self.log("test/auroc_competition", self.test_auroc_competition, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        # Gather parameters
        params = [p for p in self.classifier.parameters()]
        
        if not self.hparams.freeze_encoder:
            # Add encoder params if fine-tuning
            params += [p for p in self.encoder.parameters() if p.requires_grad]
        
        optimizer = torch.optim.AdamW(
            params=params,
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay
        )
        
        # Scheduler: Linear Warmup + Cosine Annealing
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.hparams.lr,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=0.1, # 10% warmup
            div_factor=10,
            final_div_factor=100,
            anneal_strategy='cos'
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
                "monitor": "val/loss",
            }
        }
