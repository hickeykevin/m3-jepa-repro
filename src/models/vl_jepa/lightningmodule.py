import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl
from lightning.pytorch.utilities import rank_zero_only 
from transformers import AutoModel, AutoTokenizer, AutoProcessor
from src.models.vl_jepa.components import Predictor, LLMPredictor, VICRegLoss, UnifiedRecall, full_gather
from src.utils import RankedLogger

logger: RankedLogger = RankedLogger(__name__)

class MIMIC_JEPA(pl.LightningModule):
    """
    MIMIC-JEPA: Multi-Modal Joint-Embedding Predictive Architecture for Chest Radiography
    
    Based on C-JEPA architecture (JEPA + VICReg)
    
    Key Components:
    - Vision Encoder (E_vis): ViT-Huge/14 initialized from I-JEPA
    - Text Encoder (E_txt): CXR-BERT-Specialized  
    - Multimodal Predictor (P_joint): Transformer Decoder or LLM-based
    - VICReg Loss: Prevents representation collapse

    Args:
        embed_dim: Embedding dimension (default: 1024)
        vis_model_params: Dict[str, str | int | float] Vision model parameters (default: {"name": "facebook/ijepa_vith14_1k", "finetune_n_layers": 12, "lr": 5e-6})
        text_model_params: Dict[str, str | int | float] Text model parameters (default: {"name": "microsoft/BiomedVLP-CXR-BERT-specialized", "finetune_n_layers": 0, "lr": 1e-7})
        predictor_params: Dict[str, str | int | float] Predictor parameters (default: {"predictor_type": "llm", "scheduler": "linear", "lr": 1e-4})
        scheduler: Whether to use learning rate scheduler (default: True)
    """
    
    def __init__(
        self, 
        embed_dim: int = 1024,
        vis_model_params: Dict[str, str | int | float] = {
            "name": "facebook/ijepa_vith14_1k",
            "finetune_n_layers": 12,
            "lr": 5e-6,
        },
        text_model_params: Dict[str, str | int | float] = {
            "name": "microsoft/BiomedVLP-CXR-BERT-specialized",
            "finetune_n_layers": 0,
            "lr": 1e-7,
        },
        predictor_params: Dict[str, str | int | float] = {
            "predictor_type": "llm",
            "scheduler": "linear",
            "lr": 1e-4,
            "depth": 12,
        },
        scheduler: bool = True,
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.embed_dim = embed_dim
        
        # =====================================================================
        # ENCODERS (Single set - no EMA copies needed with VICReg)
        # =====================================================================
        
        # --- Vision Encoder ($E_{vis}$) ---
        logger.info(f"Loading Vision Encoder: {vis_model_params['name']}...")
        self.vis_processor = AutoProcessor.from_pretrained(vis_model_params['name'], trust_remote_code=True)
        self.vis_encoder = AutoModel.from_pretrained(vis_model_params['name'], trust_remote_code=True)
        
        vis_dim = self.vis_encoder.config.hidden_size  # ViT-Huge: 1280
        self.vis_proj = nn.Linear(vis_dim, embed_dim)
        self.vis_ln = nn.LayerNorm(embed_dim)
        
        # --- Text Encoder ($E_{txt}$) ---
        logger.info(f"Loading Text Encoder: {text_model_params['name']}...")
        self.text_encoder = AutoModel.from_pretrained(text_model_params['name'], trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_params['name'], trust_remote_code=True)
        text_dim = self.text_encoder.config.hidden_size  # BERT: 768
        self.text_proj = nn.Linear(text_dim, embed_dim)
        self.text_ln = nn.LayerNorm(embed_dim)
        
        # =====================================================================
        # PREDICTOR
        # =====================================================================
        
        if predictor_params['predictor_type'] == "llm":
            logger.info("Using LLM-based Predictor (TinyLlama)...")
            self.predictor = LLMPredictor(embed_dim=embed_dim, depth=predictor_params['depth'])
        else:
            logger.info("Using Standard Transformer Predictor...")
            self.predictor = Predictor(embed_dim=embed_dim, depth=predictor_params['depth'])
        
        # --- Mask Tokens ---
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        
        # --- Losses ---
        self.vicreg = VICRegLoss()
        
        # =====================================================================
        # LAYER-WISE FINE-TUNING SETUP
        # =====================================================================
        self._setup_encoder_freezing(vis_model_params['finetune_n_layers'], text_model_params['finetune_n_layers'])
        
        # =====================================================================
        # METRICS
        # =====================================================================
        self.recall_ks = [1, 5, 10]
        self.val_recall = UnifiedRecall(ks=self.recall_ks)
        

    def _setup_encoder_freezing(self, finetune_vision_layers: int, finetune_text_layers: int):
        """
        Freeze encoder layers for selective fine-tuning.
        
        Strategy:
        - Vision: Freeze early layers (low-level features transfer), fine-tune last N layers
        - Text: Freeze early layers (already medical-domain), fine-tune last N layers if needed
        - 0 layers = fully frozen encoder
        
        Args:
            finetune_vision_layers: Number of final vision encoder layers to fine-tune
            finetune_text_layers: Number of final text encoder layers to fine-tune
        """
        # =====================================================================
        # Vision Encoder Freezing
        # =====================================================================
        vis_layers = self._get_encoder_layers(self.vis_encoder, "vision")
        if vis_layers is not None:
            total_vis = len(vis_layers)
            if finetune_vision_layers == 0:
                # Fully freeze vision encoder
                for param in self.vis_encoder.parameters():
                    param.requires_grad = False
                logger.info(f"  Vision Encoder: FULLY FROZEN (all {total_vis} layers)")
            elif finetune_vision_layers >= total_vis:
                # Fine-tune all layers
                logger.info(f"  Vision Encoder: FULLY TRAINABLE (all {total_vis} layers)")
            else:
                # Freeze early layers, fine-tune last N
                freeze_until = total_vis - finetune_vision_layers
                for i in range(freeze_until):
                    for param in vis_layers[i].parameters():
                        param.requires_grad = False
                logger.info(f"  Vision Encoder: Frozen first {freeze_until}/{total_vis} layers, "
                            f"fine-tuning last {finetune_vision_layers} layers")
        else:
            logger.warning("  Warning: Could not identify vision encoder layers for freezing")
        
        # =====================================================================
        # Text Encoder Freezing  
        # =====================================================================
        text_layers = self._get_encoder_layers(self.text_encoder, "text")
        if text_layers is not None:
            total_text = len(text_layers)
            if finetune_text_layers == 0:
                # Fully freeze text encoder
                for param in self.text_encoder.parameters():
                    param.requires_grad = False
                logger.info(f"  Text Encoder: FULLY FROZEN (all {total_text} layers)")
            elif finetune_text_layers >= total_text:
                # Fine-tune all layers
                logger.info(f"  Text Encoder: FULLY TRAINABLE (all {total_text} layers)")
            else:
                # Freeze early layers, fine-tune last N
                freeze_until = total_text - finetune_text_layers
                for i in range(freeze_until):
                    for param in text_layers[i].parameters():
                        param.requires_grad = False
                logger.info(f"  Text Encoder: Frozen first {freeze_until}/{total_text} layers, "
                            f"fine-tuning last {finetune_text_layers} layers")
        else:
            logger.warning("  Warning: Could not identify text encoder layers for freezing")
    
    def _get_encoder_layers(self, encoder, encoder_type: str):
        """
        Get the list of transformer layers from an encoder.
        Handles different model architectures.
        
        Args:
            encoder: The encoder model
            encoder_type: "vision" or "text" for error messages
            
        Returns:
            List of layer modules or None if not found
        """
        # Try common patterns for vision models (ViT, DeiT, etc.)
        if hasattr(encoder, 'encoder') and hasattr(encoder.encoder, 'layer'):
            return encoder.encoder.layer  # ViT-style
        elif hasattr(encoder, 'blocks'):
            return encoder.blocks  # DeiT-style
        elif hasattr(encoder, 'layers'):
            return encoder.layers  # Generic
        
        # Try common patterns for text models (BERT, RoBERTa, etc.)
        if hasattr(encoder, 'encoder') and hasattr(encoder.encoder, 'layers'):
            return encoder.encoder.layers  # Some BERT variants
        elif hasattr(encoder, 'layer'):
            return encoder.layer  # Direct layer attribute
        
        return None

    @property
    def patch_size(self):
        return self.vis_encoder.config.patch_size
        
    def encode_vision(self, img: torch.Tensor) -> torch.Tensor:
        """
        Encode image using CONTEXT vision encoder (trainable).
        
        Args:
            img: [B, C, H, W] - Preprocessed image tensor
            
        Returns:
            [B, N_patches, D] - Patch embeddings in joint space
        """
        outputs = self.vis_encoder(pixel_values=img, interpolate_pos_encoding=True)
        features = outputs.last_hidden_state
        # Drop CLS token at index 0 for patch-based prediction
        patches = features[:, 1:, :]
        return self.vis_ln(self.vis_proj(patches))

    def encode_text(self, text_list: List[str]) -> torch.Tensor:
        """
        Encode text using CONTEXT text encoder (trainable).
        
        Args:
            text_list: List of text strings
            
        Returns:
            [B, Seq, D] - Token embeddings in joint space
        """
        # Use fixed max_length with 'max_length' padding for DDP tensor shape consistency
        inputs = self.tokenizer(
            text_list, padding='max_length', truncation=True, max_length=128, return_tensors="pt"
        ).to(self.device)
        out = self.text_encoder(**inputs)
        return self.text_ln(self.text_proj(out.last_hidden_state))


    def training_step(self, batch, batch_idx):
        """
        C-JEPA Training Step (JEPA + VICReg)
        
        Architecture Overview:
        +----------------------------------------------------------------------+
        |  Image -> Encoder (all patches) -> stop_grad -> Target              |
        |                                                    v                 |
        |  Image -> Encoder (visible patches) -> Predictor -> Pred            |
        |                                                    v                 |
        |                                            Smooth L1 Loss            |
        |                                                    +                 |
        |                                            VICReg Regularization     |
        +----------------------------------------------------------------------+
        
        Key difference from EMA approach:
        - Uses SAME encoder for context and target
        - Targets use stop-gradient (no backprop)
        - VICReg prevents collapse (no EMA needed)
        """
        img_pixels = batch["image"] # [B, C, H, W]
        
        # =====================================================================
        # 1. ENCODE INPUTS
        # =====================================================================
        
        # Vision: Encode full image once
        # [B, N_patches, D] - HAS GRADIENTS (Used for Context & VicReg)
        all_patches = self.encode_vision(img_pixels)  
        B, N_patches, D = all_patches.shape

        # Vision Target: Detached copy for prediction target
        # [B, N_patches, D] - NO GRADIENTS
        target_vis = all_patches.detach() 
        
        # Text: Encode captions
        # [B, N_txt, D] - HAS GRADIENTS (Used for VicReg)
        caption_emb = self.encode_text(batch["caption"])
        
        # Text Target: Detached copy for prediction target
        # [B, N_txt, D] - NO GRADIENTS
        tgt_caption_emb = caption_emb.detach()

        # =====================================================================
        # 2. MASKING & GATHERING (Inline Logic)
        # =====================================================================
        
        grid_size = int(math.sqrt(N_patches))
        
        # Call your provided function to get lists of indices
        keep_indices_list, mask_indices_list = self.generate_block_masks(
            B, N_patches, grid_size
        )
        
        # Calculate max lengths in this batch for padding
        max_ctx_len = max(len(k) for k in keep_indices_list)
        max_tgt_len = max(len(m) for m in mask_indices_list)
        
        # Container lists
        vis_context_list = []
        vis_target_list = []
        ctx_padding_mask_list = []
        tgt_padding_mask_list = []
        
        # Loop through batch to gather and pad
        for i in range(B):
            # --- Process Context (Visible) ---
            ctx_idx = keep_indices_list[i].to(self.device)
            # Gather from all_patches (HAS GRADIENTS)
            ctx_patches = all_patches[i, ctx_idx, :] 
            
            # Pad context to max_ctx_len
            pad_len_ctx = max_ctx_len - len(ctx_idx)
            if pad_len_ctx > 0:
                padding = torch.zeros(pad_len_ctx, D, device=self.device)
                ctx_patches = torch.cat([ctx_patches, padding], dim=0)
                # Mask: False = Valid, True = Padded
                ctx_mask = torch.cat([
                    torch.zeros(len(ctx_idx), dtype=torch.bool, device=self.device),
                    torch.ones(pad_len_ctx, dtype=torch.bool, device=self.device)
                ])
            else:
                ctx_mask = torch.zeros(len(ctx_idx), dtype=torch.bool, device=self.device)
            
            vis_context_list.append(ctx_patches)
            ctx_padding_mask_list.append(ctx_mask)
            
            # --- Process Target (Masked) ---
            tgt_idx = mask_indices_list[i].to(self.device)
            # Gather from target_vis (NO GRADIENTS)
            tgt_patches = target_vis[i, tgt_idx, :]
            
            # Pad target to max_tgt_len
            pad_len_tgt = max_tgt_len - len(tgt_idx)
            if pad_len_tgt > 0:
                padding = torch.zeros(pad_len_tgt, D, device=self.device)
                tgt_patches = torch.cat([tgt_patches, padding], dim=0)
                tgt_mask = torch.cat([
                    torch.zeros(len(tgt_idx), dtype=torch.bool, device=self.device),
                    torch.ones(pad_len_tgt, dtype=torch.bool, device=self.device)
                ])
            else:
                tgt_mask = torch.zeros(len(tgt_idx), dtype=torch.bool, device=self.device)
                
            vis_target_list.append(tgt_patches)
            tgt_padding_mask_list.append(tgt_mask)
        
        # Stack to create batch tensors
        vis_context = torch.stack(vis_context_list, dim=0)       # [B, max_ctx, D]
        vis_target_vals = torch.stack(vis_target_list, dim=0)    # [B, max_tgt, D]
        ctx_padding_mask = torch.stack(ctx_padding_mask_list, dim=0) # [B, max_ctx]
        tgt_padding_mask = torch.stack(tgt_padding_mask_list, dim=0) # [B, max_tgt]

        # =====================================================================
        # 3. PREDICTIONS
        # =====================================================================
        
        # --- A. Intra-modal (Image -> Image Patch) ---
        vis_query_tokens = self.mask_token.expand(B, max_tgt_len, D)
        
        pred_vis_target = self.predictor(
            context=vis_context,
            query=vis_query_tokens,
            context_padding_mask=ctx_padding_mask,
            target_padding_mask=tgt_padding_mask
        )
        
        # --- B. Cross-modal (Image -> Text Token) ---
        B_txt, N_txt, D_txt = tgt_caption_emb.shape
        txt_query_tokens = self.mask_token.expand(B_txt, N_txt, D_txt)
        
        # Using full image (all_patches) as context for text prediction
        pred_caption = self.predictor(
            context=all_patches, 
            query=txt_query_tokens
        )
        
        # =====================================================================
        # 4. CALCULATE LOSSES
        # =====================================================================
        
        # --- Loss A: I-JEPA (Smooth L1) ---
        valid_mask = ~tgt_padding_mask  # True where valid
        valid_mask = valid_mask.unsqueeze(-1).expand_as(pred_vis_target)
        
        elementwise_loss = F.smooth_l1_loss(pred_vis_target, vis_target_vals, reduction='none')
        loss_vis = (elementwise_loss * valid_mask.float()).sum() / (valid_mask.sum() + 1e-8)
        
        # --- Loss B: Cross-Modal (Smooth L1) ---
        loss_cross_modal = F.smooth_l1_loss(pred_caption, tgt_caption_emb)

        # --- Loss C: VICReg (Local Batch - DDP-Safe) ---
        # NOTE: We compute VICReg on local batches to avoid all_gather synchronization
        # which can cause DDP deadlocks when ranks have different batch counts.
        # DDP's gradient averaging during backward() provides implicit synchronization.
        
        # 1. Pool Local Representations (Mean Pooling)
        # Vision: Mean of VALID context patches only
        ctx_valid_mask = ~ctx_padding_mask # [B, max_ctx]
        vis_sum = (vis_context * ctx_valid_mask.unsqueeze(-1)).sum(dim=1)
        vis_count = ctx_valid_mask.sum(dim=1, keepdim=True).clamp(min=1)
        vis_local_pool = vis_sum / vis_count # [B, D]
        
        # Text: Mean of all text tokens
        txt_local_pool = caption_emb.mean(dim=1) # [B, D] - WITH GRADIENTS
            
        # 2. Compute VICReg on local batch (no all_gather needed)
        vicreg_loss, vicreg_logs = self.vicreg(vis_local_pool, txt_local_pool)

        # =====================================================================
        # 5. SUMMATION & LOGGING
        # =====================================================================
        
        total_loss = loss_vis + loss_cross_modal + (0.1 * vicreg_loss)

        log_dict = {
            "train/loss_total": total_loss,
            "train/loss_vis": loss_vis,
            "train/loss_cross_modal": loss_cross_modal,
        }
        vicreg_log_dict = {f"train/{k}": v for k, v in vicreg_logs.items()}
        log_dict.update(vicreg_log_dict)
    
        return {
            "loss": total_loss,
            "log_dict": log_dict
            }

    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Compute and log metrics at the end of the training epoch."""
        # outputs is a list of dictionaries returned by each training_step
        # We need to aggregate them
        
        # Log metrics
        # If you call `self.log` on rank 0 only, you need to set `rank_zero_only=True`
        if self.trainer.global_rank == 0:
            self.log_dict(outputs["log_dict"], on_step=False, on_epoch=True, rank_zero_only=True)
            self.log("train/loss_total", outputs["loss"], on_step=False, on_epoch=True, rank_zero_only=True)

    def validation_step(self, batch, batch_idx):
        """
        Validation step to compute Recall@K.
        We use the full image to predict the findings text.
        """
        img_pixels = batch["image"]
        
        # 1. Encode Image (Context)
        all_patches = self.encode_vision(img_pixels) # [B, N_patches, D]
        
        # 2. Encode Text (Target)
        caption_emb = self.encode_text(batch["caption"]) # [B, N_txt, D]
        
        # 3. Predict Caption from Image
        B, N_txt, D = caption_emb.shape
        txt_query_tokens = self.mask_token.expand(B, N_txt, D)
        
        pred_caption = self.predictor(
            context=all_patches,
            query=txt_query_tokens
        )
        
        # 4. Pool embeddings for retrieval: [B, N, D] -> [B, D]
        # We use mean pooling across the sequence/patch dimensions
        pred_emb_pooled = pred_caption.mean(dim=1)
        target_emb_pooled = caption_emb.mean(dim=1)
        study_id = batch["study_id"]
        
        # 5. Update Metrics (Internal retrieval)
        self.val_recall.update(pred_emb_pooled, target_emb_pooled, study_id, study_id)

        return {
            "pred_emb": pred_emb_pooled,
            "target_emb": target_emb_pooled
        }

    def on_validation_epoch_end(self):
        """Compute and log Recall@K metrics at the end of the validation epoch."""
        logger.info(f"[Rank {self.global_rank}] on_validation_epoch_end started")
        
        # Unified compute() handles DDP sync internally across all ranks
        results: Dict[str, torch.Tensor] = self.val_recall.compute()
        
        self.val_recall.reset()
        
        # Add 'val/' prefix to keys for logging
        log_results = {f"val/{k}": v for k, v in results.items()}
        
        # Log all metrics
        if self.trainer.global_rank == 0:
            self.log_dict(log_results, prog_bar=True, rank_zero_only=True)
        


    def generate_block_masks(
        self, 
        B: int, 
        N: int, 
        grid_size: int, 
        num_blocks_range: Tuple[int, int] = (4, 8),
        aspect_ratio_range: Tuple[float, float] = (0.75, 1.5),
        target_coverage: float = 0.4,  # ~40% masked (60% context)
        block_area_range: Tuple[float, float] = (0.05, 0.15)  # Each block 5-15% of image
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Generate multi-block masks for I-JEPA style masking (Section 5.1.1).
        
        Algorithm:
        1. For each sample in batch, sample num_blocks in [4, 8]
        2. For each block:
           - Sample aspect ratio in [0.75, 1.5]
           - Sample block area in [5%, 15%] of total patches
           - Compute block height = sqrt(area / aspect_ratio)
           - Compute block width = height * aspect_ratio
           - Sample random top-left corner that fits in grid
           - Collect all 2D patch indices (i, j) within block
           - Convert to 1D indices: idx = i * grid_size + j
        3. Union all block indices -> mask_indices (targets to predict)
        4. Complement -> keep_indices (context visible to model)
        
        Args:
            B: Batch size
            N: Total number of patches (grid_size^2)
            grid_size: Side length of patch grid (e.g., 36 for 504/14)
            num_blocks_range: (min, max) number of blocks to sample
            aspect_ratio_range: (min, max) aspect ratio for blocks
            target_coverage: Target fraction of patches to mask (~0.4 for 60% context)
            block_area_range: (min, max) fraction of total area per block
            
        Returns:
            keep_indices: List of B tensors, each containing indices of visible patches
            mask_indices: List of B tensors, each containing indices of masked patches
        """
        keep_indices = []
        mask_indices = []
        
        for _ in range(B):
            # Track which patches are masked using a 2D boolean grid
            # True = masked (target), False = visible (context)
            mask_grid = torch.zeros((grid_size, grid_size), dtype=torch.bool)
            
            # Sample number of blocks for this sample
            num_blocks = torch.randint(
                num_blocks_range[0], 
                num_blocks_range[1] + 1, 
                (1,)
            ).item()
            
            # Generate each block
            for _ in range(num_blocks):
                # Sample aspect ratio: width / height
                aspect_ratio = (
                    aspect_ratio_range[0] + 
                    torch.rand(1).item() * (aspect_ratio_range[1] - aspect_ratio_range[0])
                )
                
                # Sample block area as fraction of total patches
                area_fraction = (
                    block_area_range[0] + 
                    torch.rand(1).item() * (block_area_range[1] - block_area_range[0])
                )
                block_area = int(area_fraction * N)
                
                # Compute block dimensions from area and aspect ratio
                # area = height * width = height * (height * aspect_ratio) = height^2 * aspect_ratio
                # height = sqrt(area / aspect_ratio)
                block_height = int(math.sqrt(block_area / aspect_ratio))
                block_width = int(block_height * aspect_ratio)
                
                # Clamp to valid range [1, grid_size]
                block_height = max(1, min(block_height, grid_size))
                block_width = max(1, min(block_width, grid_size))
                
                # Sample top-left corner such that block fits within grid
                # top can be in [0, grid_size - block_height]
                # left can be in [0, grid_size - block_width]
                max_top = grid_size - block_height
                max_left = grid_size - block_width
                
                top = torch.randint(0, max_top + 1, (1,)).item() if max_top > 0 else 0
                left = torch.randint(0, max_left + 1, (1,)).item() if max_left > 0 else 0
                
                # Mark all patches in this block as masked
                # mask_grid[top:top+height, left:left+width] = True
                mask_grid[top:top + block_height, left:left + block_width] = True
            
            # Early termination check: if we've masked too much, stop
            # (Blocks can overlap, so we might exceed target_coverage)
            current_coverage = mask_grid.sum().item() / N
            
            # Convert 2D boolean grid to 1D indices
            # Flatten: (i, j) -> i * grid_size + j
            flat_mask = mask_grid.flatten()  # [N]
            
            # Get indices where mask is True (masked/target patches)
            masked_idx = torch.where(flat_mask)[0]
            
            # Get indices where mask is False (visible/context patches)  
            visible_idx = torch.where(~flat_mask)[0]
            
            # If coverage is too low (< 30%), add more random patches
            # If coverage is too high (> 50%), randomly unmask some
            min_mask = int(0.30 * N)
            max_mask = int(0.50 * N)
            
            if len(masked_idx) < min_mask:
                # Need more masked patches - sample from visible
                num_extra = min_mask - len(masked_idx)
                perm = torch.randperm(len(visible_idx))[:num_extra]
                extra_mask = visible_idx[perm]
                masked_idx = torch.cat([masked_idx, extra_mask])
                # Recompute visible
                all_idx = torch.arange(N)
                visible_mask = torch.ones(N, dtype=torch.bool)
                visible_mask[masked_idx] = False
                visible_idx = all_idx[visible_mask]
                
            elif len(masked_idx) > max_mask:
                # Too many masked - randomly keep some as visible
                num_unmask = len(masked_idx) - max_mask
                perm = torch.randperm(len(masked_idx))
                masked_idx = masked_idx[perm[num_unmask:]]
                # Recompute visible
                all_idx = torch.arange(N)
                visible_mask = torch.ones(N, dtype=torch.bool)
                visible_mask[masked_idx] = False
                visible_idx = all_idx[visible_mask]
            
            keep_indices.append(visible_idx)
            mask_indices.append(masked_idx)
        
        return keep_indices, mask_indices

    def configure_optimizers(self):
        """
        Configure optimizer with layer-wise discriminative learning rates.
        
        Optimization Strategy:
        - Vision Encoder (unfrozen): 5e-6 (lower LR for pre-trained weights)
        - Text Encoder (unfrozen): 1e-7 (very low LR, already medical-domain)
        - Projection Layers: 1e-4 (moderate LR, task-specific)
        - Predictor: 1e-4 (moderate LR, learning from scratch)
        - Mask Token: 1e-4 (moderate LR, learning from scratch)
        
        Scheduler: Linear warmup (5%) -> Cosine decay
        """
        # Get global batch size for LR scaling
        batch_size = self.trainer.datamodule.batch_size if hasattr(self.trainer, 'datamodule') and self.trainer.datamodule is not None else 32
        world_size = self.trainer.world_size
        global_batch_size = batch_size * world_size
        
        # =====================================================================
        # LAYER-WISE LEARNING RATES
        # =====================================================================
        param_groups = []
        
        # 1. Vision Encoder - Low LR for pre-trained weights
        vis_params = [p for p in self.vis_encoder.parameters() if p.requires_grad]
        if vis_params:
            vis_lr = self.hparams.vis_model_params['lr']  # Lower LR for vision encoder
            param_groups.append({
                'params': vis_params,
                'lr': vis_lr,
                'name': 'vision_encoder'
            })
            logger.info(f"  Vision Encoder: {len(vis_params)} param tensors, LR={vis_lr:.2e}")
        
        # 2. Text Encoder - Very Low LR (medical-domain, minimal adaptation)
        text_params = [p for p in self.text_encoder.parameters() if p.requires_grad]
        if text_params:
            text_lr = self.hparams.text_model_params['lr']  # Very low LR for text encoder
            param_groups.append({
                'params': text_params,
                'lr': text_lr,
                'name': 'text_encoder'
            })
            logger.info(f"  Text Encoder: {len(text_params)} param tensors, LR={text_lr:.2e}")
        
        # 3. Projection Layers - Moderate LR (task-specific adaptation)
        proj_lr = 1e-4
        proj_params = (
            list(self.vis_proj.parameters()) +
            list(self.vis_ln.parameters()) +
            list(self.text_proj.parameters()) +
            list(self.text_ln.parameters())
        )
        param_groups.append({
            'params': proj_params,
            'lr': proj_lr,
            'name': 'projections'
        })
        logger.info(f"  Projection Layers: LR={proj_lr:.2e}")
        
        # 4. Predictor - Moderate LR (learning from scratch)
        pred_lr = self.hparams.predictor_params['lr']
        param_groups.append({
            'params': self.predictor.parameters(),
            'lr': pred_lr,
            'name': 'predictor'
        })
        logger.info(f"  Predictor: LR={pred_lr:.2e}")
        
        # 5. Mask Token - Moderate LR
        param_groups.append({
            'params': [self.mask_token],
            'lr': pred_lr,
            'name': 'mask_token'
        })
        logger.info(f"  Mask Token: LR={pred_lr:.2e}")
        
        # Create optimizer with parameter groups
        optimizer = torch.optim.AdamW(
            param_groups,
            betas=(0.9, 0.999),
            weight_decay=0.05
        )
        
        # =====================================================================
        # LR SCHEDULER
        # =====================================================================
        total_epochs = self.trainer.max_epochs
        warmup_epochs = int(0.05 * total_epochs)
        warmup_epochs = max(1, warmup_epochs)  # At least 1 epoch warmup

        return_object = {
            "optimizer": optimizer,
        }
        
        if self.hparams.scheduler:
            # Linear warmup for all parameter groups
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01,  # Start at 1% of each group's LR
                end_factor=1.0,     # End at 100% of each group's LR
                total_iters=warmup_epochs
            )
            
            # Cosine decay: each group's LR -> min_lr
            min_lr = 1e-6
            cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_epochs - warmup_epochs,
                eta_min=min_lr
            )
            
            # Chain the schedulers
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_epochs]
            )
            
            logger.info(f"\nLR Schedule: {warmup_epochs} epoch warmup -> cosine decay to {min_lr:.2e}")
            logger.info(f"Global batch size: {global_batch_size} (batch_size={batch_size} x world_size={world_size})")
            
            return_object["lr_scheduler"] = {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            }
        
        return return_object
