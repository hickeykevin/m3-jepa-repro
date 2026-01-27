import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from transformers import BertModel, BertTokenizer
import lightning.pytorch as pl
from typing import Any, Tuple, Dict, List

from src.models.m3_jepa.vision_handlers import VisionModelFactory

def compute_erank(embeddings: torch.Tensor) -> torch.Tensor:
    """Computes Effective Rank of a batch of embeddings with high precision."""
    if embeddings.size(0) < 2:
        return torch.tensor(1.0, device=embeddings.device)
    
    # Use float64 for SVD stability
    x = embeddings.to(torch.float64)
    x_centered = x - x.mean(dim=0)
    
    try:
        # Singular Value Decomposition
        _, S, _ = torch.linalg.svd(x_centered, full_matrices=False)
        
        # Normalize singular values to a probability distribution
        s_sum = S.sum()
        if s_sum < 1e-10:
            return torch.tensor(1.0, device=embeddings.device)
        p = S / s_sum
        
        # Entropy
        entropy = -torch.sum(p * torch.log(p + 1e-10))
        return torch.exp(entropy).to(embeddings.dtype)
    except Exception:
        return torch.tensor(1.0, device=embeddings.device)

class MLP(nn.Module):
    """A standard 3-layer MLP predictor."""
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class SimpleJEPA(pl.LightningModule):
    def __init__(
        self, 
        image_encoder_name: str = "microsoft/resnet-50",
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        hidden_dim: int = 2048,
        proxy_tasks: List[str] = ["text2image", "image2text"],
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # 1. Vision Encoder: Use Faculty to match DataModule
        handler = VisionModelFactory.create_handler(image_encoder_name)
        handler.load_model(image_encoder_name)
        self.vision_handler = handler
        self.vision_encoder = handler.model
        self.vision_dim = self.vision_encoder.config.hidden_size
        
        # 2. Text Encoder: BERT
        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")
        self.text_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.text_dim = self.text_encoder.config.hidden_size
        
        # 3. Predictors (3-layer MLPs)
        self.text_to_image_predictor = MLP(self.text_dim, self.vision_dim, hidden_dim)
        self.image_to_text_predictor = MLP(self.vision_dim, self.text_dim, hidden_dim)
        
        # 4. Freeze logic
        self._freeze_encoders()
        
        self.validation_step_outputs = []

    def _freeze_encoders(self):
        # Unfreeze the whole vision encoder to adapt to medical domain
        for param in self.vision_encoder.parameters():
            param.requires_grad = True

        # Unfreeze last 2 layers of BERT (alignment is easier on text)
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        for i in [10, 11]:
            for param in self.text_encoder.encoder.layer[i].parameters():
                param.requires_grad = True
        
        # Ensure predictors are trainable
        for param in self.text_to_image_predictor.parameters():
            param.requires_grad = True
        for param in self.image_to_text_predictor.parameters():
            param.requires_grad = True

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Get Vision Embedding (B, D_v)
        v_out = self.vision_encoder(pixel_values=images)
        # Handle HuggingFace ResNet output sequence [B, C, H, W]
        # ResnetHandler.get_embedding returns [B, Seq, C]
        v_emb_seq = self.vision_handler.get_embedding(v_out)
        v_emb = v_emb_seq.mean(dim=1) # Global Pool
        
        # Get Text Embedding ([CLS] token) (B, D_t)
        t_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        t_emb = t_out.last_hidden_state[:, 0, :]
        
        return v_emb, t_emb

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        images, captions = batch["images"], batch["captions"]
        tokens = self.text_tokenizer(captions, padding=True, truncation=True, return_tensors="pt").to(self.device)
        
        # Alternate tasks every iteration
        if batch_idx % 2 == 0:
            # Task: text2image
            t_out = self.text_encoder(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])
            t_emb = t_out.last_hidden_state[:, 0, :]
            
            with torch.no_grad():
                v_out = self.vision_encoder(pixel_values=images)
                v_emb = self.vision_handler.get_embedding(v_out).mean(dim=1)
            
            pred_v = self.text_to_image_predictor(t_emb)
            loss = F.mse_loss(pred_v, v_emb)
            self.log("train/t2i_loss", loss, prog_bar=True)
        else:
            # Task: image2text
            v_out = self.vision_encoder(pixel_values=images)
            v_emb = self.vision_handler.get_embedding(v_out).mean(dim=1)
            
            with torch.no_grad():
                t_out = self.text_encoder(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])
                t_emb = t_out.last_hidden_state[:, 0, :]
                
            pred_t = self.image_to_text_predictor(v_emb)
            loss = F.mse_loss(pred_t, t_emb)
            self.log("train/i2t_loss", loss, prog_bar=True)

        self.log("train/loss", loss)
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> List[Dict]:
        images, captions = batch["images"], batch["captions"]
        tokens = self.text_tokenizer(captions, padding=True, truncation=True, return_tensors="pt").to(self.device)
        
        v_emb, t_emb = self(images, tokens["input_ids"], tokens["attention_mask"])
        
        # Eval t2i
        pred_v = self.text_to_image_predictor(t_emb)
        loss_t2i = F.mse_loss(pred_v, v_emb)
        
        # Eval i2t
        pred_t = self.image_to_text_predictor(v_emb)
        loss_i2t = F.mse_loss(pred_t, t_emb)
        
        self.log("val/loss", (loss_t2i + loss_i2t) / 2, prog_bar=True, sync_dist=True)
        self.log("val/t2i_loss", loss_t2i, sync_dist=True)
        self.log("val/i2t_loss", loss_i2t, sync_dist=True)
        
        # Store for eRank
        self.validation_step_outputs.append({
            "v_emb": v_emb.detach(),
            "t_emb": t_emb.detach()
        })
        
        return [
            {"task": "text2image", "pred_embedding": pred_v.detach(), "target_embedding": v_emb.detach()},
            {"task": "image2text", "pred_embedding": pred_t.detach(), "target_embedding": t_emb.detach()}
        ]

    def on_validation_epoch_end(self):
        if not self.validation_step_outputs:
            return
            
        all_v = torch.cat([x["v_emb"] for x in self.validation_step_outputs], dim=0)
        all_t = torch.cat([x["t_emb"] for x in self.validation_step_outputs], dim=0)
        
        erank_v = compute_erank(all_v)
        erank_t = compute_erank(all_t)
        
        self.log("diag/erank_vision", erank_v, sync_dist=True)
        self.log("diag/erank_text", erank_t, sync_dist=True)
        
        self.validation_step_outputs.clear()

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, 
            lr=self.hparams.learning_rate, 
            weight_decay=self.hparams.weight_decay
        )
        return optimizer
