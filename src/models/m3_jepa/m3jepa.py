# Copyright 2025 Geely AI Lab
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import pdb
import sys
from typing import Any, Dict, Literal, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.distributed.nn as dist_nn
from transformers import AutoModel, AutoModelForCausalLM

from src.models.m3_jepa.MMoE import MLP_predictor, MoE_predictor
from src.models.m3_jepa.text_handlers import TextModelHandler
from src.models.m3_jepa.vision_handlers import VisionModelHandler

# Configure logging
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger(__name__)


class M3Jepa(nn.Module):
    """Multi-modal Joint Embedding Predictive Architecture (JEPA) model.

    This model integrates vision and text encoders with a predictor (MLP or MMoE)
    for text-to-image and image-to-text tasks, using L2 and contrastive losses.

    Args:
        image_encoder_name (str): Name of the image encoder model.
        text_encoder_name (str): Name of the text encoder model.
        num_experts (int): Number of experts for MMoE predictor.
        hidden_size (int): Size of hidden layers in predictor.
        k_expert (int): Number of top experts to select in MMoE.
        dropout_rate (float): Dropout probability.
        predictor_type (str): Type of predictor ('mlp' or 'mmoe_mlp').
    """

    def __init__(
        self,
        image_handler: "VisionModelHandler",
        text_handler: "TextModelHandler",
        vision_encoder_params: dict,
        text_encoder_params: dict,
        num_experts: int = 8,
        hidden_size: int = 512,
        k_expert: int = 2,
        dropout_rate: float = 0.1,
        predictor_type: Literal["mlp", "mmoe_mlp"] = "mmoe_mlp",
        temperature: float = 0.03,
        l2_weight: float = 1.0,
        cl_weight: float = 1.0,
        **kwargs,
    ):
        super().__init__()

        self.image_handler = image_handler
        self.text_handler = text_handler
        self.temperature = temperature
        self.l2_weight = l2_weight
        self.cl_weight = cl_weight
        
        # Determine pretraining status per modality
        self.vision_pretrained = vision_encoder_params.get("pretrained", True)
        self.text_pretrained = text_encoder_params.get("pretrained", True)

        # Load models via handlers and store in handler attributes
        self.image_handler.load_model(vision_encoder_params["name"], pretrained=self.vision_pretrained)
        self.text_handler.load_model(text_encoder_params["name"], pretrained=self.text_pretrained)

        # Optionally apply LoRA (only for pretrained components)
        vision_lora_layers = vision_encoder_params.get("lora_layers")
        if self.vision_pretrained and vision_lora_layers is not None and vision_lora_layers > 0:
            logger.info(f"Applying LoRA to vision encoder ({vision_lora_layers} layers)...")
            self.image_handler.apply_lora(vision_lora_layers)
        
        text_lora_layers = text_encoder_params.get("lora_layers")
        if self.text_pretrained and text_lora_layers is not None and text_lora_layers > 0:
            logger.info(f"Applying LoRA to text encoder ({text_lora_layers} layers)...")
            self.text_handler.apply_lora(text_lora_layers)

        # Optionally unfreeze layers for direct fine-tuning
        vision_trainable_layers = vision_encoder_params.get("trainable_layers")
        if vision_trainable_layers is not None and vision_trainable_layers > 0:
            logger.info(f"Unfreezing {vision_trainable_layers} vision layers for direct fine-tuning...")
            self.image_handler.unfreeze_layers(vision_trainable_layers)
        
        text_trainable_layers = text_encoder_params.get("trainable_layers")
        if text_trainable_layers is not None and text_trainable_layers > 0:
            logger.info(f"Unfreezing {text_trainable_layers} text layers for direct fine-tuning...")
            self.text_handler.unfreeze_layers(text_trainable_layers)

        self.task_map = {
            "text2image": self._text2image_forward,
            "image2text": self._image2text_forward,
        }

        # Get dimensions from model configs
        image_dim = self.image_handler.model.config.hidden_size
        text_dim = self.text_handler.model.config.hidden_size

        logger.info(f"Image model dim: {image_dim}, Text model dim: {text_dim}")
        # Initialize the rest (predictors, embeddings, etc.)
        self._initialize_components(
            image_dim,
            text_dim,
            num_experts,
            hidden_size,
            k_expert,
            dropout_rate,
            predictor_type,
        )

        self._initialize_weights()

        logger.info(f"Initialized M3Jepa with predictor: {predictor_type} and regularization: contrastive")

    def _initialize_components(
        self,
        image_dim: int,
        text_dim: int,
        num_experts: int,
        hidden_size: int,
        k_expert: int,
        dropout_rate: float,
        predictor_type: str,
    ) -> None:
        """Initialize model components (predictors, embeddings, etc.)."""
        # Modality embeddings
        self.image_to_text_embedding = nn.Parameter(torch.empty(1, 1, image_dim))
        self.text_to_image_embedding = nn.Parameter(torch.empty(1, 1, text_dim))

        # Predictor
        if predictor_type == "mlp":
            self.predictor = MLP_predictor(
                hidden_sizes=[hidden_size, hidden_size],
                image_dim=image_dim,
                text_dim=text_dim,
                drop=dropout_rate,
            )
        elif predictor_type == "mmoe_mlp":
            self.predictor = MoE_predictor(
                num_experts=num_experts,
                image_dim=image_dim,
                text_dim=text_dim,
                hidden_size=hidden_size,
                k=k_expert,
                dropout=dropout_rate,
            )
        else:
            raise ValueError(
                f"Invalid predictor_type: {predictor_type}. Expected 'mlp' or 'mmoe_mlp'."
            )

        # Contrastive learning embeddings (Projector Heads)
        # Deepened to 2-layer MLP for non-linear feature extraction
        self.cl_image_emb = nn.Sequential(
            nn.Linear(image_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size)
        )
        self.cl_text_emb = nn.Sequential(
            nn.Linear(text_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size)
        )

        # Loss weights
        self.task_weights = {"text2image": 0.5, "image2text": 0.5}

    def _initialize_weights(self) -> None:
        """Initialize weights using Kaiming uniform initialization."""

        def init_linear(layer: nn.Module) -> None:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

        nn.init.kaiming_uniform_(self.image_to_text_embedding, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.text_to_image_embedding, nonlinearity="relu")
        self.cl_image_emb.apply(init_linear)
        self.cl_text_emb.apply(init_linear)

    def _compute_loss(
        self,
        pred_emb: torch.Tensor,
        target_emb: torch.Tensor,
        cl_source_emb: torch.Tensor,
        cl_target_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute combined L2 and regularization (contrastive or VICReg) loss.

        Args:
            pred_emb (torch.Tensor): Predicted embedding.
            target_emb (torch.Tensor): Target embedding for L2 loss.
            cl_source_emb (torch.Tensor): Source embedding for regularization.
            cl_target_emb (torch.Tensor): Target embedding for regularization.

        Returns:
            Tuple[torch.Tensor, Dict[str, torch.Tensor]]: Weighted combined loss and a dictionary of individual loss components.
        """
        l2_loss = loss_fn_1(pred_emb, target_emb)
        metrics = {"l2_loss": l2_loss.detach()}
        
        reg_loss = symmetric_contrastive_loss(cl_source_emb, cl_target_emb, self.temperature)
        metrics["contrastive_loss"] = reg_loss.detach()

        total_loss = self.cl_weight * reg_loss + self.l2_weight * l2_loss
        return total_loss, metrics

    def forward(
        self,
        text_input_ids: torch.Tensor,
        text_attention_mask: torch.Tensor,
        image_pixel_values: torch.Tensor | dict[str, torch.Tensor],
        task: str,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through the M3Jepa model.

        Args:
            text_input_ids (torch.Tensor): Text input IDs.
            text_attention_mask (torch.Tensor): Text attention mask.
            image_pixel_values (torch.Tensor): Image pixel values.
            task (str): Task type ('text2image' or 'image2text').

        Returns:
            Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                Weighted loss, metrics dict, predicted embedding, target L2 embedding,
                contrastive source embedding, contrastive target embedding.

        Raises:
            ValueError: If task is not 'text2image' or 'image2text'.
            RuntimeError: If encoders are not loaded.
        """
        if self.image_handler.model is None or self.text_handler.model is None:
            raise RuntimeError("Encoders not loaded. Handlers must load models first.")

        if task not in self.task_map:
            raise ValueError(
                f"Invalid task: {task}. Expected 'text2image' or 'image2text'."
            )

        # Get raw model outputs using handler's internal model
        text_output = self.text_handler.model(
            input_ids=text_input_ids, attention_mask=text_attention_mask
        )

        image_output = self.image_handler.model.forward(pixel_values=image_pixel_values)

        text_embedding = self.text_handler.get_embedding(text_output)
        image_embedding = self.image_handler.get_embedding(image_output)

        return self.task_map[task](text_embedding, image_embedding)

    def _text2image_forward(
        self, 
        text_embedding: torch.Tensor, 
        image_embedding: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for text-to-image task.

        Args:
            text_embedding (torch.Tensor): Source text embedding.
            image_embedding (torch.Tensor): Source image embedding.

        Returns:
            Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                Weighted loss, metrics dict, and embeddings.
        """
        t2i_embedding = self.text_to_image_embedding.expand(
            text_embedding.shape[0], text_embedding.shape[1], -1
        )
        text_embedding = text_embedding + t2i_embedding

        # Prediction: Map Text -> Image sequence (Local-to-Local)
        num_patches = image_embedding.shape[1]
        pred_image_emb, cl_text_emb = self.predictor(text_embedding, "text2image", target_len=num_patches)
        
        # L2 targets are individual patches
        l2_image_emb = image_embedding.detach()

        # CL targets use the first token (CLS token) for a sharp global signal
        cl_text_emb_pooled = cl_text_emb[:, 0, :]
        cl_image_emb_pooled = self.cl_image_emb(image_embedding)[:, 0, :]

        loss, metrics = self._compute_loss(
            pred_image_emb, l2_image_emb, cl_text_emb_pooled, cl_image_emb_pooled
        )
        return (
            self.task_weights["text2image"] * loss,
            metrics,
            pred_image_emb,
            l2_image_emb,
            cl_text_emb_pooled,
            cl_image_emb_pooled,
        )

    def _image2text_forward(
        self, 
        text_embedding: torch.Tensor, 
        image_embedding: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for image-to-text task.

        Args:
            text_embedding (torch.Tensor): Source text embedding.
            image_embedding (torch.Tensor): Source image embedding.

        Returns:
            Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                Weighted loss, metrics dict, and embeddings.
        """
        i2t_embedding = self.image_to_text_embedding.expand(
            image_embedding.shape[0], image_embedding.shape[1], -1
        )
        image_embedding = image_embedding + i2t_embedding

        # Prediction: Map Image -> Text sequence (Local-to-Local)
        num_tokens = text_embedding.shape[1]
        pred_text_emb, cl_image_emb = self.predictor(image_embedding, "image2text", target_len=num_tokens)
        
        # L2 targets are individual tokens
        l2_text_emb = text_embedding.detach()

        # CL targets use the first token (CLS token) for a sharp global signal
        cl_image_emb_pooled = cl_image_emb[:, 0, :]
        cl_text_emb_pooled = self.cl_text_emb(text_embedding)[:, 0, :]

        loss, metrics = self._compute_loss(pred_text_emb, l2_text_emb, cl_image_emb_pooled, cl_text_emb_pooled)
        return (
            self.task_weights["image2text"] * loss,
            metrics,
            pred_text_emb,
            l2_text_emb,
            cl_image_emb_pooled,
            cl_text_emb_pooled,
        )


def contrastive_loss(
    pred: torch.Tensor, target: torch.Tensor, temperature: float = 0.03
) -> torch.Tensor:
    """Compute contrastive loss between predicted and target embeddings.

    Supports DDP by gathering target embeddings from all ranks to provide a larger
    pool of negative samples.

    Args:
        pred (torch.Tensor): Predicted embeddings, shape (batch_size, embedding_dim).
        target (torch.Tensor): Target embeddings, shape (batch_size, embedding_dim).
        temperature (float, optional): Temperature scaling factor. Defaults to 0.03.

    Returns:
        torch.Tensor: Contrastive loss value.

    Raises:
        ValueError: If pred and target have incompatible shapes or are on different devices.
    """
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
    if pred.device != target.device:
        raise ValueError("Pred and target must be on the same device")

    pred = F.normalize(pred, dim=1)
    target = F.normalize(target, dim=1)

    if dist.is_initialized():
        # DDP Path: Gather targets from all GPUs to increase negative sample count
        # dist_nn.all_gather preserves gradients
        all_targets = torch.cat(dist_nn.all_gather(target), dim=0)
        
        # Calculate similarity with global pool
        # [Local_BS, D] @ [Global_BS, D].T -> [Local_BS, Global_BS]
        logits = torch.matmul(pred, all_targets.t()) / temperature
        
        # Calculate global labels based on rank
        rank = dist.get_rank()
        batch_size = pred.size(0)
        labels = torch.arange(batch_size, device=logits.device) + rank * batch_size
    else:
        # Standard local path
        logits = torch.matmul(pred, target.t()) / temperature
        labels = torch.arange(pred.size(0), device=logits.device)
        
    loss = F.cross_entropy(logits, labels)
    return loss


def symmetric_contrastive_loss(
    image_embed: torch.Tensor, text_embed: torch.Tensor, temperature: float = 0.03
) -> torch.Tensor:
    """Compute symmetric contrastive loss for image and text embeddings.

    Args:
        image_embed (torch.Tensor): Image embeddings, shape (batch_size, embedding_dim).
        text_embed (torch.Tensor): Text embeddings, shape (batch_size, embedding_dim).
        temperature (float, optional): Temperature scaling factor. Defaults to 0.03.

    Returns:
        torch.Tensor: Symmetric contrastive loss value, averaged over image-to-text and text-to-image directions.

    Raises:
        ValueError: If embeddings have incompatible shapes or are on different devices.
    """
    image_to_text_loss = contrastive_loss(image_embed, text_embed, temperature)
    text_to_image_loss = contrastive_loss(text_embed, image_embed, temperature)
    loss = (image_to_text_loss + text_to_image_loss) / 2

    return loss





def loss_fn_1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute smooth L1 loss between predicted and target embeddings.

    Args:
        pred (torch.Tensor): Predicted embeddings, shape (batch_size, embedding_dim).
        target (torch.Tensor): Target embeddings, shape (batch_size, embedding_dim).

    Returns:
        torch.Tensor: Smooth L1 loss value.

    Raises:
        ValueError: If pred and target have incompatible shapes or are on different devices.
    """
    loss = F.smooth_l1_loss(pred, target)

    return loss
