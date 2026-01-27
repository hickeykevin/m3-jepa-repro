import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl

from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat
from typing import List, Optional, Dict
import torch.distributed as dist
import hashlib
from transformers import AutoModel
from src.utils import RankedLogger
from tqdm import trange

logger: RankedLogger = RankedLogger(__name__)



class UnifiedRecall(Metric):
    """
    Unified Recall@K metric that computes multiple K values in a single pass.
    Drastically reduces memory usage and DDP communication overhead by gathering data once.
    """
    full_state_update = False
    higher_is_better = True

    def __init__(self, ks: List[int] = [1, 5, 10], chunk_size: int = 1024):
        super().__init__()
        self.ks = sorted(ks)
        self.chunk_size = chunk_size

        # States for embeddings and IDs
        self.add_state("source_embs", default=[], dist_reduce_fx="cat")
        self.add_state("target_embs", default=[], dist_reduce_fx="cat")
        self.add_state("source_ids", default=[], dist_reduce_fx="cat")
        self.add_state("target_ids", default=[], dist_reduce_fx="cat")

    def update(self, source_embs: torch.Tensor, target_embs: torch.Tensor, source_ids=None, target_ids=None):
        """Update metrics with a batch of embeddings and optional IDs."""
        # Clean detach and move to device
        source = F.normalize(source_embs.detach(), dim=1)
        target = F.normalize(target_embs.detach(), dim=1)

        self.source_embs.append(source)
        self.target_embs.append(target)

        if source_ids is not None:
            if isinstance(source_ids, list) and isinstance(source_ids[0], str):
                # Hash strings to unique long integers for gathering
                source_ids_val = torch.tensor([
                    int(hashlib.md5(sid.encode()).hexdigest(), 16) % (2**63) 
                    for sid in source_ids
                ], device=self.device, dtype=torch.long)
            else:
                source_ids_val = torch.as_tensor(source_ids, device=self.device, dtype=torch.long)
            self.source_ids.append(source_ids_val)
        
        if target_ids is not None:
            if isinstance(target_ids, list) and isinstance(target_ids[0], str):
                target_ids_val = torch.tensor([
                    int(hashlib.md5(tid.encode()).hexdigest(), 16) % (2**63) 
                    for tid in target_ids
                ], device=self.device, dtype=torch.long)
            else:
                target_ids_val = torch.as_tensor(target_ids, device=self.device, dtype=torch.long)
            self.target_ids.append(target_ids_val)

    def compute(self) -> Dict[str, torch.Tensor]:
        """Gather all data across GPUs and compute all Recall@K values."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        logger.info(f"[Rank {rank}] UnifiedRecall.compute() called. source_embs len: {len(self.source_embs)}")
        
        # IMPORTANT: Always call dim_zero_cat first to ensure DDP sync happens on all ranks.
        # Even if local list is empty, we must participate in the all_gather.
        # Early returns before sync cause DDP deadlocks!
        
        # torchmetrics automatically handles gathering these lists across GPUs here
        all_source = dim_zero_cat(self.source_embs) if len(self.source_embs) > 0 else None
        all_target = dim_zero_cat(self.target_embs) if len(self.target_embs) > 0 else None
        all_s_ids = dim_zero_cat(self.source_ids) if len(self.source_ids) > 0 else None
        all_t_ids = dim_zero_cat(self.target_ids) if len(self.target_ids) > 0 else None
        
        logger.info(f"[Rank {rank}] After dim_zero_cat. all_source shape: {all_source.shape if all_source is not None else None}")
        
        # Now safe to check for empty after sync occurred
        if all_source is None or all_source.size(0) == 0:
            return {f"Recall@{k}": torch.tensor(0.0, device=self.device) for k in self.ks}

        num_queries = all_source.size(0)
        # Initialize counts for each requested K
        correct_counts = {k: torch.tensor(0, device=self.device, dtype=torch.long) for k in self.ks}
        max_k = max(self.ks)

        # Progress bar configuration (DDP-safe: only show on rank 0)
        disable_tqdm = dist.is_initialized() and dist.get_rank() != 0
        
        # Chunked computation to save memory on each GPU
        for i in range(0, num_queries, self.chunk_size):
            end_i = min(i + self.chunk_size, num_queries)
            query_chunk = all_source[i:end_i]
            
            # [chunk_size, total_samples]
            sims = query_chunk @ all_target.t()
            # [chunk_size, max_k]
            top_k_indices = torch.topk(sims, max_k, dim=1).indices

            if all_s_ids is not None and all_t_ids is not None:
                q_ids = all_s_ids[i:end_i].unsqueeze(1) # [chunk_size, 1]
                r_ids = all_t_ids[top_k_indices]         # [chunk_size, max_k]
                match_matrix = (r_ids == q_ids)         # [chunk_size, max_k]
            else:
                # Identity retrieval (standard)
                correct_idx = torch.arange(i, end_i, device=self.device).unsqueeze(1)
                match_matrix = (top_k_indices == correct_idx)

            # Update all K counts in one pass
            for k in self.ks:
                correct_counts[k] += match_matrix[:, :k].any(dim=1).sum()

        return {f"Recall@{k}": count.float() / num_queries for k, count in correct_counts.items()}


# # --- 1. VICReg Loss (Standard) ---
# class VICRegLoss(nn.Module):
#     def __init__(self, std_coeff=25.0, cov_coeff=1.0, gamma=1.0):
#         super().__init__()
#         self.std_coeff = std_coeff
#         self.cov_coeff = cov_coeff
#         self.gamma = gamma

#     def forward(self, x, y):
#         # x: Prediction, y: Target
#         batch_size = x.shape[0]
#         dim = x.shape[1]

#         # 1. Invariance (MSE)
#         repr_loss = F.mse_loss(x, y)

#         # 2. Variance (Hinge)
#         # Calculate std over the GLOBAL batch
#         std_x = torch.sqrt(x.var(dim=0) + 1e-4)
#         std_y = torch.sqrt(y.var(dim=0) + 1e-4)
        
#         std_loss = torch.mean(F.relu(self.gamma - std_x)) + \
#                    torch.mean(F.relu(self.gamma - std_y))

#         # 3. Covariance
#         x_norm = x - x.mean(dim=0)
#         y_norm = y - y.mean(dim=0)
        
#         cov_x = (x_norm.T @ x_norm) / (batch_size - 1)
#         cov_y = (y_norm.T @ y_norm) / (batch_size - 1)
        
#         cov_loss = self._off_diagonal(cov_x).pow_(2).sum().div(dim) + \
#                    self._off_diagonal(cov_y).pow_(2).sum().div(dim)

#         return (self.std_coeff * std_loss + 
#                 self.cov_coeff * cov_loss)

#     def _off_diagonal(self, x):
#         n, m = x.shape
#         return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class FullGatherLayer(torch.autograd.Function):
    """
    Gathers tensors from all process groups with gradient support.
    Essential for VICReg global statistics in DDP.
    """
    @staticmethod
    def forward(ctx, tensor):
        ctx.batch_size = tensor.shape[0]
        # Skip if not in distributed mode
        if not (dist.is_available() and dist.is_initialized()):
            return tensor
            
        world_size = dist.get_world_size()
        output = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.all_gather(output, tensor)
        return torch.cat(output, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        # Skip if not in distributed mode
        if not (dist.is_available() and dist.is_initialized()):
            return grad_output
            
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        # Extract the portion of the gradient that belongs to this rank
        return grad_output[rank * ctx.batch_size : (rank + 1) * ctx.batch_size]

def full_gather(tensor):
    return FullGatherLayer.apply(tensor)


class VICRegLoss(nn.Module):
    def __init__(
        self,
        sim_coeff: float = 25.0,
        std_coeff: float = 25.0,
        cov_coeff: float = 1.0,
        epsilon: float = 1e-4
    ):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff
        self.epsilon = epsilon

    def off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        """
        Expects x and y to ALREADY be the global batch 
        (shape: [Global_Batch_Size, Dim])
        """
        # A. Invariance
        sim_loss = F.mse_loss(x, y)

        # B. Variance
        # Calculate std across the batch dimension
        std_x = torch.sqrt(x.var(dim=0) + self.epsilon)
        std_y = torch.sqrt(y.var(dim=0) + self.epsilon)
        
        std_loss = torch.mean(F.relu(1 - std_x)) / 2 + \
                   torch.mean(F.relu(1 - std_y)) / 2

        # C. Covariance
        batch_size = x.shape[0]
        num_features = x.shape[1]
        
        x_centered = x - x.mean(dim=0)
        y_centered = y - y.mean(dim=0)
        
        cov_x = (x_centered.T @ x_centered) / (batch_size - 1)
        cov_y = (y_centered.T @ y_centered) / (batch_size - 1)
        
        cov_loss = self.off_diagonal(cov_x).pow_(2).sum().div(num_features) + \
                   self.off_diagonal(cov_y).pow_(2).sum().div(num_features)

        loss = (
            self.sim_coeff * sim_loss +
            self.std_coeff * std_loss +
            self.cov_coeff * cov_loss
        )
        
        return loss, {"vicreg_sim": sim_loss, "vicreg_std": std_loss, "vicreg_cov": cov_loss}

# class VICRegLoss(nn.Module):
#     """
#     VICReg Regularization Loss (Section 5.2.2)
    
#     Prevents representation collapse by enforcing:
#     1. Variance: Each embedding dimension has variance >= 1
#     2. Covariance: Embedding dimensions are decorrelated
    
#     Formulas per Report:
#     - L_var = (1/d) * sum_j max(0, 1 - sqrt(Var(Z_{:,j})))
#     - L_cov = (1 / d(d-1)) * sum_{i≠j} Cov(Z)_{i,j}^2
#     """
    
#     def __init__(self, lambda_var: float = 0.1, lambda_cov: float = 0.1):
#         super().__init__()
#         self.lambda_var = lambda_var
#         self.lambda_cov = lambda_cov

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """
#         Compute VICReg loss.
        
#         Args:
#             x: [B, D] - Batch of embeddings
            
#         Returns:
#             Scalar loss value
#         """
#         # Gather embeddings from all GPUs to compute global statistics
#         # This prevents collapse when local batch size is small
        
#         B, D = x.shape
#         if B <= 1:
#             return torch.tensor(0.0, device=x.device, requires_grad=True)

#         # =====================================================================
#         # Variance Loss (Section 5.2.2)
#         # L_var = (1/d) * sum_j max(0, 1 - sqrt(Var(Z_{:,j})))
#         # =====================================================================
#         std_x = torch.sqrt(x.var(dim=0) + 1e-04)  # [D]
#         var_loss = torch.mean(F.relu(1.0 - std_x))

#         # =====================================================================
#         # Covariance Loss (Section 5.2.2)
#         # L_cov = (1 / d(d-1)) * sum_{i≠j} Cov(Z)_{i,j}^2
#         # =====================================================================
#         x_centered = x - x.mean(dim=0)
#         cov_matrix = (x_centered.T @ x_centered) / (B - 1)  # [D, D]
        
#         # Extract off-diagonal elements (i ≠ j)
#         diag_mask = torch.eye(D, device=x.device).bool()
#         off_diag = cov_matrix[~diag_mask]
        
#         # Correct normalization: 1 / (d * (d-1))
#         cov_loss = off_diag.pow(2).sum() / (D * (D - 1))

#         return self.lambda_var * var_loss + self.lambda_cov * cov_loss

class Predictor(nn.Module):
    """
    Multi-Modal Predictor: 12-layer Transformer Decoder (Section 4.3)
    
    Architecture per Report:
    - 12-layer Transformer Decoder
    - Self-attention on mask tokens (queries)
    - Cross-attention to context embeddings
    
    Computational Flow:
    ┌─────────────────────────────────────────────────────────────────┐
    │  Input:                                                        │
    │    context: [B, N_ctx, D] - Visible patch/token embeddings     │
    │    query:   [B, N_tgt, D] - Learnable mask tokens              │
    │                                                                │
    │  TransformerDecoderLayer (x12):                                │
    │    1. Self-Attention(query, query, query)                      │
    │       - Queries attend to each other                           │
    │    2. Cross-Attention(query, context, context)                 │
    │       - Queries attend to context (memory)                     │
    │    3. FFN(query)                                               │
    │                                                                │
    │  Output: [B, N_tgt, D] - Predicted target embeddings           │
    └─────────────────────────────────────────────────────────────────┘
    
    This is the STANDARD architecture matching nn.TransformerDecoder.
    """
    
    def __init__(
        self, 
        embed_dim: int = 1024, 
        depth: int = 12, 
        num_heads: int = 16, 
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_target_len: int = 1296  # Max patches for 504x504 @ patch_size=14
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_target_len = max_target_len
        
        # Learnable positional embeddings for target/query positions
        # This helps the predictor understand WHICH patch position it's predicting
        self.target_pos_embed = nn.Parameter(torch.zeros(1, max_target_len, embed_dim))
        nn.init.trunc_normal_(self.target_pos_embed, std=0.02)
        
        # Standard Transformer Decoder (Sequence-to-Sequence style)
        # nn.TransformerDecoderLayer expects (tgt, memory):
        #   tgt = Mask Tokens/Queries (what we want to predict)
        #   memory = Context Embeddings (what we condition on)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-LN is more stable than Post-LN
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=depth)
        self.output_norm = nn.LayerNorm(embed_dim)
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(
        self, 
        context: torch.Tensor, 
        query: torch.Tensor,
        context_padding_mask: Optional[torch.Tensor] = None,
        target_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of the Predictor.
        
        Args:
            context: [B, N_ctx, D] - Context embeddings (visible patches/tokens)
            query:   [B, N_tgt, D] - Query embeddings (mask tokens to fill)
            context_padding_mask: [B, N_ctx] - True where context is padded (optional)
            target_padding_mask:  [B, N_tgt] - True where target is padded (optional)
            
        Returns:
            [B, N_tgt, D] - Predicted embeddings for masked positions
        """
        B, N_tgt, D = query.shape
        
        # Add positional embeddings to queries
        # This tells the predictor which spatial position each query corresponds to
        pos_embed = self.target_pos_embed[:, :N_tgt, :]
        query = query + pos_embed
        
        # nn.TransformerDecoder(tgt, memory, tgt_mask, memory_mask, tgt_key_padding_mask, memory_key_padding_mask)
        # - tgt_key_padding_mask: [B, N_tgt] - True where tgt should be ignored
        # - memory_key_padding_mask: [B, N_ctx] - True where memory should be ignored
        out = self.decoder(
            tgt=query, 
            memory=context,
            tgt_key_padding_mask=target_padding_mask,
            memory_key_padding_mask=context_padding_mask
        )
        
        return self.output_norm(out)


class LLMPredictor(nn.Module):
    """
    LLM-Initialized Predictor (Section 4.3)
    
    Per Report:
    "We propose initializing the predictor using the first 12 layers of Llama-3-8B 
    (or a similar high-quality LLM), adapted to the embedding dimension via adapter layers."
    
    Architecture:
    ┌─────────────────────────────────────────────────────────────────┐
    │  Input:                                                        │
    │    context: [B, N_ctx, D_jepa]                                 │
    │    query:   [B, N_tgt, D_jepa]                                 │
    │                                                                │
    │  1. Project to LLM dimension:                                  │
    │     context -> [B, N_ctx, D_llm]                               │
    │     query   -> [B, N_tgt, D_llm]                               │
    │                                                                │
    │  2. Concatenate: [context, query] -> [B, N_ctx + N_tgt, D_llm] │
    │                                                                │
    │  3. Create Block Attention Mask:                               │
    │     ┌─────────┬─────────┐                                      │
    │     │ Ctx→Ctx │ Ctx→Qry │  ← Context can't see Query           │
    │     │   ✓     │   ✗     │                                      │
    │     ├─────────┼─────────┤                                      │
    │     │ Qry→Ctx │ Qry→Qry │  ← Query can see everything          │
    │     │   ✓     │   ✓     │                                      │
    │     └─────────┴─────────┘                                      │
    │                                                                │
    │  4. LLM Forward (first num_layers only)                        │
    │                                                                │
    │  5. Extract Query outputs: hidden[:, N_ctx:, :]                │
    │                                                                │
    │  6. Project back: [B, N_tgt, D_llm] -> [B, N_tgt, D_jepa]      │
    └─────────────────────────────────────────────────────────────────┘
    
    Why use LLM weights?
    - Pre-trained LLM layers have learned rich semantic reasoning
    - Even without generating text, the attention patterns are beneficial
    - VL-JEPA found this significantly boosts performance
    """
    
    def __init__(
        self, 
        llm_model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        embed_dim: int = 1024, 
        depth: Optional[int] = 12,
        freeze_llm: bool = False
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        
        logger.info(f"Loading Predictor LLM: {llm_model_name}...")
        llm_full = AutoModel.from_pretrained(llm_model_name, trust_remote_code=True)
        self.llm_dim = llm_full.config.hidden_size
        
        # Truncate to first num_layers if specified (per report: "first 12 layers")
        if depth is not None:
            self._truncate_llm_layers(llm_full, depth)
        
        self.llm = llm_full
        
        # Optionally freeze LLM weights
        if freeze_llm:
            for param in self.llm.parameters():
                param.requires_grad = False
            logger.info("  LLM weights frozen.")
        
        # Adapter layers to map between JEPA space (D_jepa) and LLM space (D_llm)
        # Input adapter: D_jepa -> D_llm
        self.input_proj = nn.Sequential(
            nn.Linear(embed_dim, self.llm_dim),
            nn.LayerNorm(self.llm_dim)
        )
        
        # Output adapter: D_llm -> D_jepa
        self.output_proj = nn.Sequential(
            nn.Linear(self.llm_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        
        logger.info(f"  LLM dim: {self.llm_dim}, JEPA dim: {embed_dim}")
        logger.info(f"  Using {depth if depth else 'all'} layers")
        
    def _truncate_llm_layers(self, llm, num_layers: int):
        """Truncate LLM to use only the first num_layers."""
        # Handle different LLM architectures
        if hasattr(llm, 'model') and hasattr(llm.model, 'layers'):
            # LlamaModel structure
            original_num = len(llm.model.layers)
            llm.model.layers = llm.model.layers[:num_layers]
            logger.info(f"  Truncated LLM from {original_num} to {num_layers} layers")
        elif hasattr(llm, 'layers'):
            # Direct layers attribute
            original_num = len(llm.layers)
            llm.layers = llm.layers[:num_layers]
            logger.info(f"  Truncated LLM from {original_num} to {num_layers} layers")
        elif hasattr(llm, 'h'):
            # GPT-2 style
            original_num = len(llm.h)
            llm.h = llm.h[:num_layers]
            logger.info(f"  Truncated LLM from {original_num} to {num_layers} layers")
        else:
            logger.warning("  Warning: Could not truncate LLM layers (unknown architecture)")

    def _create_block_attention_mask(
        self, 
        N_ctx: int, 
        N_tgt: int, 
        device: torch.device, 
        dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Create block attention mask for LLM forward pass.
        
        Attention Pattern (per Section 4.3):
        - Context tokens: Self-attention only (don't see query/target)
        - Query tokens: Cross-attend to context + self-attend to queries
        
        Visual representation for N_ctx=3, N_tgt=2:
        
                    Keys (what we attend TO)
                   C0  C1  C2  Q0  Q1
               C0 [ 1   1   1   0   0 ]
        Queries   C1 [ 1   1   1   0   0 ]  ← Context only sees context
        (FROM)    C2 [ 1   1   1   0   0 ]
               Q0 [ 1   1   1   1   1 ]  ← Query sees everything
               Q1 [ 1   1   1   1   1 ]
               
        Returns: [1, 1, total_len, total_len] additive mask (0 = attend, -inf = mask)
        """
        total_len = N_ctx + N_tgt
        
        # Start with all attend (1)
        mask = torch.ones((total_len, total_len), device=device, dtype=dtype)
        
        # Block out Context -> Query attention (upper right block)
        mask[:N_ctx, N_ctx:] = 0
        
        # Convert to additive mask: 0 where attend, -inf where masked
        min_val = torch.finfo(dtype).min
        additive_mask = torch.where(mask == 1, 0.0, min_val)
        
        # Expand for batch and heads: [1, 1, total_len, total_len]
        return additive_mask.unsqueeze(0).unsqueeze(0)
        
    def forward(
        self, 
        context: torch.Tensor, 
        query: torch.Tensor,
        context_padding_mask: Optional[torch.Tensor] = None,
        target_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of the LLM Predictor.
        
        Args:
            context: [B, N_ctx, D_jepa] - Context embeddings
            query:   [B, N_tgt, D_jepa] - Query embeddings (mask tokens)
            context_padding_mask: [B, N_ctx] - True where padded (optional)
            target_padding_mask:  [B, N_tgt] - True where padded (optional)
            
        Returns:
            [B, N_tgt, D_jepa] - Predicted embeddings
        """
        B, N_ctx, _ = context.shape
        _, N_tgt, _ = query.shape
        
        # 1. Project to LLM dimension
        ctx_emb = self.input_proj(context)   # [B, N_ctx, D_llm]
        qry_emb = self.input_proj(query)     # [B, N_tgt, D_llm]
        
        # 2. Concatenate: [Context, Query]
        inputs_embeds = torch.cat([ctx_emb, qry_emb], dim=1)  # [B, N_ctx + N_tgt, D_llm]
        
        # 3. Create block attention mask
        attention_mask = self._create_block_attention_mask(
            N_ctx, N_tgt, 
            device=inputs_embeds.device, 
            dtype=inputs_embeds.dtype
        )
        # Expand to batch: [B, 1, total_len, total_len]
        attention_mask = attention_mask.expand(B, -1, -1, -1)
        
        # 4. Handle padding masks if provided
        if context_padding_mask is not None or target_padding_mask is not None:
            # Combine into a single padding mask
            if context_padding_mask is None:
                context_padding_mask = torch.zeros(B, N_ctx, dtype=torch.bool, device=inputs_embeds.device)
            if target_padding_mask is None:
                target_padding_mask = torch.zeros(B, N_tgt, dtype=torch.bool, device=inputs_embeds.device)
            
            # [B, N_ctx + N_tgt]
            padding_mask = torch.cat([context_padding_mask, target_padding_mask], dim=1)
            
            # Apply padding to attention mask
            # Padded positions should not be attended to
            min_val = torch.finfo(inputs_embeds.dtype).min
            padding_mask_expanded = padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, total_len]
            attention_mask = attention_mask.masked_fill(padding_mask_expanded, min_val)
        
        # 5. LLM Forward
        outputs = self.llm(
            inputs_embeds=inputs_embeds, 
            attention_mask=attention_mask,
            use_cache=False
        )
        
        # 6. Extract Query Outputs (last N_tgt tokens)
        hidden_states = outputs.last_hidden_state  # [B, N_ctx + N_tgt, D_llm]
        query_out = hidden_states[:, N_ctx:, :]    # [B, N_tgt, D_llm]
        
        # 7. Project back to JEPA dimension
        return self.output_proj(query_out)  # [B, N_tgt, D_jepa]