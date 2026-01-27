import torch
from torch import Tensor
import torchmetrics
from typing import List, Optional, Union
from torchmetrics.utilities import dim_zero_cat


class RecallAtK(torchmetrics.Metric):
    """
    RecallAtK computes the Recall@K retrieval metric for embedding-based retrieval tasks.

    This implementation is DDP-safe by using list states with 'cat' reduction,
    allowing all processes to accumulate their local embeddings and then
    automatically concatenate them across processes when compute() is called.
    """

    # Important: This enables proper DDP synchronization
    full_state_update = (
        False  # Each batch is independent, allows better DDP performance
    )

    higher_is_better = True

    def __init__(self, k: int, chunk_size: int = 100, **kwargs) -> None:
        super().__init__(**kwargs)
        self.k = k
        self.chunk_size = chunk_size

        # Use list states with 'cat' reduction for DDP compatibility
        self.add_state("source_embs", default=[], dist_reduce_fx="cat")
        self.add_state("target_embs", default=[], dist_reduce_fx="cat")
        self.add_state("source_ids", default=[], dist_reduce_fx="cat")
        self.add_state("target_ids", default=[], dist_reduce_fx="cat")
        self.target_captions: list[str] = []

    def update(
        self,
        source_embs: torch.Tensor,
        target_embs: torch.Tensor,
        source_ids: Optional[torch.Tensor] = None,
        target_ids: Optional[torch.Tensor] = None,
        target_captions: Optional[list] = None,
    ) -> None:
        """
        Accumulate embeddings from a batch, and optionally ids and captions.
        """
        # Normalize embeddings
        source = torch.nn.functional.normalize(source_embs.detach(), dim=1)
        target = torch.nn.functional.normalize(target_embs.detach(), dim=1)

        # Append to list states
        self.source_embs.append(source)
        self.target_embs.append(target)

        if source_ids is not None:
            self.source_ids.append(source_ids)
        if target_ids is not None:
            self.target_ids.append(target_ids)

        if target_captions is not None:
            self.target_captions.extend(target_captions)

    def reset(self) -> None:
        super().reset()
        self.target_captions.clear()

    def compute(self) -> torch.Tensor:
        """
        Compute Recall@K on all accumulated embeddings from all processes.
        """
        if len(self.source_embs) == 0 or len(self.target_embs) == 0:
            return torch.tensor(0.0, device=self.device)

        # 1. Sync Tensors (automatically handled by torchmetrics because of dist_reduce_fx="cat")
        all_source: Tensor = dim_zero_cat(self.source_embs)
        all_target: Tensor = dim_zero_cat(self.target_embs)
        
        all_source_ids: Optional[Tensor] = None
        if len(self.source_ids) > 0:
            all_source_ids = dim_zero_cat(self.source_ids)
            
        all_target_ids: Optional[Tensor] = None
        if len(self.target_ids) > 0:
            all_target_ids = dim_zero_cat(self.target_ids)

        # 2. Sync Strings (Manual for DDP)
        # torchmetrics doesn't support strings in add_state, so we all_gather_object
        if torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            if world_size > 1 and len(self.target_captions) < all_target.size(0):
                gathered_captions = [[] for _ in range(world_size)]
                torch.distributed.all_gather_object(gathered_captions, self.target_captions)
                # Flatten the list of lists in order of rank
                self.target_captions = [
                    cap for rank_caps in gathered_captions for cap in rank_caps
                ]

        return self._compute_recall(all_source, all_target, all_source_ids, all_target_ids)

    def get_all_embeddings(self):
        """
        Returns all accumulated source and target embeddings as tensors.
        """
        all_source: Tensor = dim_zero_cat(self.source_embs)
        all_target: Tensor = dim_zero_cat(self.target_embs)
        return all_source, all_target

    def get_closest_k_targets(self, query_emb: torch.Tensor, k: int = 1):
        """
        Given a query embedding, returns the closest k target embeddings, etc.
        """
        # Ensure query_emb is 2D
        if query_emb.dim() == 1:
            query_emb = query_emb.unsqueeze(0)
        query_emb = torch.nn.functional.normalize(query_emb.detach(), dim=1)

        _, all_target = self.get_all_embeddings()
        sims = torch.matmul(query_emb, all_target.t()).squeeze(0)
        scores, indices = torch.topk(sims, k)
        closest_embs = all_target[indices]

        if self.target_captions and len(self.target_captions) == all_target.shape[0]:
            closest_captions = [self.target_captions[i] for i in indices.tolist()]
        else:
            closest_captions = None
        return closest_embs, indices, scores, closest_captions

    def _compute_recall(
        self, 
        all_source: torch.Tensor, 
        all_target: torch.Tensor,
        all_source_ids: Optional[torch.Tensor] = None,
        all_target_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute recall@k for the full dataset using a vectorized approach."""
        num_queries = all_source.size(0)
        correct_count = 0

        # Compute similarities in chunks to manage memory
        for i in range(0, num_queries, self.chunk_size):
            end_i = min(i + self.chunk_size, num_queries)
            query_chunk = all_source[i:end_i]

            # Compute similarities for this chunk against all targets
            # sims shape: [chunk_size, num_targets]
            sims = query_chunk @ all_target.t()

            # Get the indices of the top_k similarities for each query
            top_k_indices = torch.topk(sims, self.k, dim=1).indices

            if all_source_ids is not None and all_target_ids is not None:
                # ID-based matching: success if any retrieved target sharing the same ID as query
                query_ids_chunk = all_source_ids[i:end_i].unsqueeze(1) # [chunk_size, 1]
                retrieved_ids = all_target_ids[top_k_indices] # [chunk_size, k]
                
                # Check if query_id is in retrieved_ids
                correct_count += (retrieved_ids == query_ids_chunk).any(dim=1).sum()
            else:
                # Index-based matching: success if query index i retrieved target index i
                correct_indices = torch.arange(
                    i, end_i, device=all_source.device
                ).unsqueeze(1)
                correct_count += (top_k_indices == correct_indices).any(dim=1).sum()

        recall_at_k = correct_count / num_queries
        return torch.tensor(recall_at_k, device=all_source.device)




class CaptionAttributeAccuracy(RecallAtK):
    """
    Computes accuracy of a specific caption attribute (color, shape, background, region).
    Inherits from RecallAtK to leverage embedding accumulation and retrieval logic.
    """

    def __init__(self, attribute: str, **kwargs) -> None:
        """
        Args:
            attribute: One of "color", "shape", "background", "region"
        """
        super().__init__(k=1, **kwargs)
        self.attribute = attribute
        self.add_state("target_attrs", default=[], dist_reduce_fx="cat")

        # Import constants for mapping
        from src.data.synthetic.datamodule import (
            SHAPES,
            SHAPE_COLORS,
            BACKGROUND_COLORS,
        )
        import re
        self.re = re

        self.mapping = {}
        if attribute == "color":
            self.mapping = {c: i for i, c in enumerate(SHAPE_COLORS)}
        elif attribute == "shape":
            self.mapping = {s: i for i, s in enumerate(SHAPES)}
        elif attribute == "background":
            self.mapping = {c: i for i, c in enumerate(BACKGROUND_COLORS)}
        elif attribute == "region":
            regions = ["upper left", "lower left", "upper right", "lower right"]
            self.mapping = {r: i for i, r in enumerate(regions)}
        else:
            raise ValueError(f"Unknown attribute: {attribute}")

    def update(
        self,
        source_embs: torch.Tensor,
        target_embs: torch.Tensor,
        source_ids: Optional[torch.Tensor] = None,
        target_ids: Optional[torch.Tensor] = None,
        target_captions: Optional[list] = None,
    ) -> None:
        super().update(
            source_embs=source_embs, 
            target_embs=target_embs, 
            source_ids=source_ids, 
            target_ids=target_ids, 
            target_captions=target_captions
        )

        if target_captions:
            pattern = r"the image is a (\w+) colored (\w+) with a (\w+) background, in the (\w+ \w+) section"
            batch_attrs = []
            for cap in target_captions:
                match = self.re.match(pattern, cap)
                val = -1
                if match:
                    groups = match.groups()
                    # 0: color, 1: shape, 2: background, 3: region
                    if self.attribute == "color":
                        key = groups[0]
                    elif self.attribute == "shape":
                        key = groups[1]
                    elif self.attribute == "background":
                        key = groups[2]
                    elif self.attribute == "region":
                        key = groups[3]
                    
                    val = self.mapping.get(key, -1)
                
                batch_attrs.append(val)

            self.target_attrs.append(
                torch.tensor(batch_attrs, device=source_embs.device)
            )

    def compute(self) -> torch.Tensor:
        if len(self.source_embs) == 0 or len(self.target_embs) == 0:
            return torch.tensor(0.0, device=self.device)

        all_source = dim_zero_cat(self.source_embs)
        all_target = dim_zero_cat(self.target_embs)
        all_attrs = dim_zero_cat(self.target_attrs)

        num_queries = all_source.size(0)
        total_correct = 0
        
        # Compute in chunks to save memory
        for i in range(0, num_queries, self.chunk_size):
            end_i = min(i + self.chunk_size, num_queries)
            query_chunk = all_source[i:end_i]
            
            # Retrieval: Find closest target for each query
            # sims: [chunk_size, num_targets]
            sims = query_chunk @ all_target.t()
            
            # top_indices: [chunk_size]
            top_indices = torch.topk(sims, k=1, dim=1).indices.squeeze(1)
            
            # Get attributes of retrieved items
            retrieved_attrs = all_attrs[top_indices]
            
            # Get attributes of ground truth items (assuming 1-to-1 correspondence for validation)
            gt_attrs = all_attrs[i:end_i]
            
            # Compare (ignore -1 which indicates parse failure)
            valid_mask = (gt_attrs != -1) & (retrieved_attrs != -1)
            matches = (retrieved_attrs == gt_attrs) & valid_mask
            
            total_correct += matches.float().sum()
            
        return total_correct / num_queries


class EffectiveRank(torchmetrics.Metric):
    """
    Computes the Effective Rank (eRank) of a set of embeddings.
    eRank(X) = exp(H(singular_values / sum(singular_values)))
    where H is the Shannon entropy.
    
    This metric is useful for detecting representation collapse in JEPA/self-supervised models.
    """
    full_state_update: bool = True
    higher_is_better: bool = True
    is_differentiable: bool = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Use list state with 'cat' reduction for DDP compatibility.
        # This will automatically accumulate and concatenate tensors from all processes.
        self.add_state("embeddings", default=[], dist_reduce_fx="cat")

    def update(self, x: torch.Tensor):
        """
        Update state with a batch of embeddings.
        Args:
            x (torch.Tensor): Embedding tensor of shape (batch, dim)
        """
        if x.ndim != 2:
            # Handle (B, Seq, Dim) by mean pooling if necessary, but 
            # ideally the model should pass pooled embeddings.
            if x.ndim == 3:
                x = x.mean(dim=1)
            else:
                raise ValueError(f"Expected 2D or 3D tensor, got {x.ndim}D")
                
        self.embeddings.append(x.detach())

    def compute(self) -> torch.Tensor:
        """
        Compute the effective rank over all accumulated embeddings.
        """
        # torchmetrics fuses the list into a tensor if dist_reduce_fx="cat" was used.
        all_embeddings = dim_zero_cat(self.embeddings)
        
        if all_embeddings.numel() == 0:
            return torch.tensor(0.0, device=self.device)
            
        # Move to CPU and float64 for stable linalg.svd
        all_embeddings_double = all_embeddings.cpu().to(torch.float64)
        
        # Need at least 2 samples for variance/SVD
        if all_embeddings_double.size(0) < 2:
            return torch.tensor(1.0, device=self.device)
            
        # 1. Standardize (Center only)
        x_centered = all_embeddings_double - all_embeddings_double.mean(dim=0)
        
        # 2. Singular Value Decomposition
        try:
            _, S, _ = torch.linalg.svd(x_centered, full_matrices=False)
            
            # 3. Normalize singular values
            s_sum = S.sum()
            if s_sum < 1e-10:
                return torch.tensor(1.0, device=self.device)
                
            p = S / s_sum
            
            # 4. Calculate Shannon Entropy
            entropy = -torch.sum(p * torch.log(p + 1e-10))
            
            # 5. Effective Rank is the exponential of the entropy
            erank = torch.exp(entropy).to(self.device).to(all_embeddings.dtype)
            
            return erank
        except Exception as e:
            return torch.tensor(1.0, device=self.device)

class MoEUsageMetric(torchmetrics.Metric):
    """
    Tracks the usage distribution of experts in an MoE layer.
    Computes the Coefficient of Variation (CV) as a measure of load balancing health.
    """
    full_state_update: bool = True
    higher_is_better: bool = False # Lower CV is better (more balanced)
    
    def __init__(self, num_experts: int, **kwargs):
        super().__init__(**kwargs)
        self.num_experts = num_experts
        # Track counts of how many times each expert was selected
        self.add_state("counts", default=torch.zeros(num_experts), dist_reduce_fx="sum")
        self.add_state("total_samples", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, topk_indices: torch.Tensor):
        """
        Args:
            topk_indices: Tensor of shape [..., k] containing expert indices.
        """
        # Flatten to [N]
        indices = topk_indices.reshape(-1)
        # Bincount on the current batch
        batch_counts = torch.bincount(indices, minlength=self.num_experts).to(self.counts.dtype)
        self.counts += batch_counts
        # Each sample in topk_indices (usually [B, Seq, K]) counts as 1 sample 
        # but we care about the spread of activations.
        self.total_samples += topk_indices.shape[0]

    def compute(self) -> torch.Tensor:
        """
        Computes Coefficient of Variation (CV) = Std(counts) / Mean(counts)
        """
        if self.counts.sum() == 0:
            return torch.tensor(0.0, device=self.device)
            
        std = torch.std(self.counts)
        mean = torch.mean(self.counts)
        
        if mean == 0:
            return torch.tensor(0.0, device=self.device)
            
        return std / (mean + 1e-10)


import lightning.pytorch as pl
from lightning.pytorch.utilities import rank_zero_only

class MoEMonitoringCallback(pl.Callback):
    """
    Callback to monitor MoE predictor health by hooking into the gating mechanism.
    Logs Coefficient of Variation (CV) and expert usage distribution.
    """
    def __init__(self, log_prefix: str = "moe/"):
        super().__init__()
        self.log_prefix = log_prefix
        self.metric = None
        self._hook_handle = None

    def _get_predictor(self, pl_module):
        # Dig into M3Jepa structure
        if hasattr(pl_module, "model") and pl_module.model is not None:
            if hasattr(pl_module.model, "predictor"):
                return pl_module.model.predictor
        return None

    def on_fit_start(self, trainer, pl_module):
        predictor = self._get_predictor(pl_module)
        # Only attach if it's an MoE predictor (has a gate)
        if predictor is not None and hasattr(predictor, "gate") and hasattr(predictor, "num_experts"):
            self.metric = MoEUsageMetric(num_experts=predictor.num_experts).to(pl_module.device)
            
            # Register forward hook to capture gating indices
            def hook(module, input, output):
                # output of gate is [B, Seq, num_experts]
                # We need to replicate the topk logic from MoE_predictor._forward_moe
                k = predictor.k
                _, topk_indices = torch.topk(output, k, dim=-1)
                self.metric.update(topk_indices.detach())

            self._hook_handle = predictor.gate.register_forward_hook(hook)
        else:
            print("[MoEMonitoringCallback] No MoE predictor found. Callback will be inactive.")

    def on_train_epoch_end(self, trainer, pl_module):
        if self.metric is not None:
            cv = self.metric.compute()
            pl_module.log(f"{self.log_prefix}train_cv", cv, sync_dist=True, on_epoch=True)
            
            # Optionally log raw distribution as a histogram or individual values if rank 0
            if trainer.is_global_zero:
                counts = self.metric.counts.cpu().tolist()
                for i, count in enumerate(counts):
                    pl_module.log(f"{self.log_prefix}expert_{i}_usage", count, on_epoch=True)
            
            self.metric.reset()

    def on_teardown(self, trainer, pl_module):
        if self._hook_handle is not None:
            self._hook_handle.remove()
