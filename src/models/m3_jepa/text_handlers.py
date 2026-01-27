import abc
import logging
from opcode import hasarg
from typing import List, override, Optional

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoModelForCausalLM

from src.utils import RankedLogger

logger = RankedLogger(__name__)


class TextModelHandler(nn.Module, abc.ABC):
    """Abstract base class for handling different text models and applying LoRA."""

    def __init__(self):
        super().__init__()
        self.model = None
        self.tokenizer = None
        self.optimizer: Optional[torch.optim.Optimizer] = None



    @abc.abstractmethod
    def load_model(self, model_name: str, pretrained: bool = True):
        """Load the text model and store as self.model."""
        pass

    @abc.abstractmethod
    def apply_lora(self, num_layers: int = 3):
        """Apply LoRA to the specified number of layers of self.model."""
        pass

    @abc.abstractmethod
    def unfreeze_layers(self, num_layers: int = 0):
        """Unfreeze the specified number of layers of self.model for direct fine-tuning."""
        pass

    @abc.abstractmethod
    def get_embedding(self, model_output) -> torch.Tensor:
        """Extract and process embeddings from the model's output."""
        pass


# -------------------------- TextModelHandler --------------------------
#
class BertModelHandler(TextModelHandler):
    """Handles Bert-like models."""

    def load_model(self, model_name: str, pretrained: bool = True):
        """Load Bert model with default settings and store as self.model."""
        if pretrained:
            self.model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        else:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
            self.model = AutoModel.from_config(config)

        for param in self.model.parameters():
            param.requires_grad = not pretrained

    def apply_lora(self, num_layers: int = 3):
        if self.model is None:
            raise RuntimeError("Model must be loaded before applying LoRA.")
        if num_layers == 0:
            logger.info("No LoRA layers requested.")
            return
        layers = self.model.encoder.layer
        total_layers = len(layers)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers for LoRA, but model has {total_layers}. Using {total_layers}."
            )
            num_layers = total_layers
        selected_layers = layers[-num_layers:]
        logger.info(f"Applying LoRA to {num_layers} of {total_layers} text layers")
        lora_config = LoraConfig(
            r=4,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="lora_only",
            init_lora_weights="pissa",
            target_modules=["query", "key", "value"],
        )
        for layer in selected_layers:
            layer.attention.self = get_peft_model(layer.attention.self, lora_config)
            for name, param in layer.named_parameters():
                if "lora" in name.lower():
                    param.requires_grad = True

    def unfreeze_layers(self, num_layers: int = 0):
        """Unfreeze the last N layers of BERT for direct fine-tuning."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before unfreezing layers.")
        if num_layers == 0:
            return

        layers = self.model.encoder.layer
        total_layers = len(layers)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers to unfreeze, but model has {total_layers}. Unfreezing all {total_layers}."
            )
            num_layers = total_layers
        selected_layers = layers[-num_layers:]
        logger.info(f"Unfreezing internal weights of the last {num_layers} of {total_layers} text layers")
        for layer in selected_layers:
            for param in layer.parameters():
                param.requires_grad = True

    def get_embedding(self, model_output) -> torch.Tensor:
        """Averages the last two hidden states."""
        if (
            len(model_output.hidden_states) > 1
            and model_output.hidden_states[-1].shape
            == model_output.hidden_states[-2].shape
        ):
            embedding = torch.mean(torch.stack(model_output.hidden_states[-2:]), dim=0)
        else:
            embedding = model_output.last_hidden_state
        return embedding


class DebertaV3ModelHandler(TextModelHandler):
    """Handles Deberta-v3-base models."""

    def load_model(self, model_name: str, pretrained: bool = True):
        """Load DebertaV3 model with default settings and store as self.model."""
        if pretrained:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, output_hidden_states=True
            )
        else:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
            self.model = AutoModelForCausalLM.from_config(config)

        self.model.config.use_flash_attention_2 = True
        self.model.config.gradient_checkpointing = True

        # Freeze all parameters initially if pretrained, otherwise keep them trainable
        for param in self.model.parameters():
            param.requires_grad = not pretrained

    def apply_lora(self, num_layers: int = 3):
        """Apply LoRA to DebertaV3 attention layers of self.model."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before applying LoRA.")

        if num_layers == 0:
            logger.info("No LoRA layers requested.")
            return

        layer_container = self.model.deberta.encoder.layer
        total_layers = len(layer_container)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers for LoRA, but model has {total_layers}. Using {total_layers}."
            )
            num_layers = total_layers

        selected_layers = layer_container[-num_layers:]
        logger.info(f"Applying LoRA to {num_layers} of {total_layers} text layers")

        lora_config = LoraConfig(
            peft_type="feature_extraction",
            r=4,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="lora_only",
            init_lora_weights="pissa",
            target_modules=["query_proj", "value_proj"],
        )

        for layer in selected_layers:
            layer.attention.self = get_peft_model(layer.attention.self, lora_config)
            # Enable gradients for LoRA parameters
            for name, param in layer.named_parameters():
                if "lora" in name.lower():
                    param.requires_grad = True

    def unfreeze_layers(self, num_layers: int = 0):
        """Unfreeze the last N layers of DebertaV3 for direct fine-tuning."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before unfreezing layers.")
        if num_layers == 0:
            return

        layer_container = self.model.deberta.encoder.layer
        total_layers = len(layer_container)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers to unfreeze, but model has {total_layers}. Unfreezing all {total_layers}."
            )
            num_layers = total_layers

        selected_layers = layer_container[-num_layers:]
        logger.info(f"Unfreezing internal weights of the last {num_layers} of {total_layers} text layers")

        for layer in selected_layers:
            for param in layer.parameters():
                param.requires_grad = True

    @override
    def get_embedding(self, model_output) -> torch.Tensor:
        """Averages the last two hidden states."""
        if (
            len(model_output.hidden_states) > 1
            and model_output.hidden_states[-1].shape
            == model_output.hidden_states[-2].shape
        ):
            embedding = torch.mean(torch.stack(model_output.hidden_states[-2:]), dim=0)
        else:
            embedding = model_output.last_hidden_state
        return embedding


class LlamaModelHandler(TextModelHandler):
    """Handles Llama-like models."""

    def load_model(self, model_name: str, pretrained: bool = True):
        """Load Llama model with default settings and store as self.model."""
        if pretrained:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, output_hidden_states=True
            )
        else:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
            self.model = AutoModelForCausalLM.from_config(config)

        self.model.config.use_flash_attention_2 = True
        self.model.config.gradient_checkpointing = True

        # Freeze all parameters initially if pretrained, otherwise keep them trainable
        for param in self.model.parameters():
            param.requires_grad = not pretrained

    def apply_lora(self, num_layers: int = 3):
        """Apply LoRA to Llama attention layers of self.model."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before applying LoRA.")

        if num_layers == 0:
            logger.info("No LoRA layers requested.")
            return

        layer_container = self.model.model.layers
        total_layers = len(layer_container)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers for LoRA, but model has {total_layers}. Using {total_layers}."
            )
            num_layers = total_layers

        selected_layers = layer_container[-num_layers:]
        logger.info(f"Applying LoRA to {num_layers} of {total_layers} text layers")

        lora_config = LoraConfig(
            peft_type="feature_extraction",
            r=4,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="lora_only",
            init_lora_weights="pissa",
            target_modules=["q_proj", "v_proj"],
        )

        for layer in selected_layers:
            layer.self_attn = get_peft_model(layer.self_attn, lora_config)
            # Enable gradients for LoRA parameters
            for name, param in layer.named_parameters():
                if "lora" in name.lower():
                    param.requires_grad = True

    def unfreeze_layers(self, num_layers: int = 0):
        """Unfreeze the last N layers of Llama for direct fine-tuning."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before unfreezing layers.")
        if num_layers == 0:
            return

        layer_container = self.model.model.layers
        total_layers = len(layer_container)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers to unfreeze, but model has {total_layers}. Unfreezing all {total_layers}."
            )
            num_layers = total_layers

        selected_layers = layer_container[-num_layers:]
        logger.info(f"Unfreezing internal weights of the last {num_layers} of {total_layers} text layers")

        for layer in selected_layers:
            for param in layer.parameters():
                param.requires_grad = True

    @override
    def get_embedding(self, model_output) -> torch.Tensor:
        """Averages the last two hidden states."""
        if (
            len(model_output.hidden_states) > 1
            and model_output.hidden_states[-1].shape
            == model_output.hidden_states[-2].shape
        ):
            embedding = torch.mean(torch.stack(model_output.hidden_states[-2:]), dim=0)
        else:
            embedding = model_output.last_hidden_state
        return embedding


class DistilBertModelHandler(TextModelHandler):
    """Handles DistilBert-like models."""

    def load_model(self, model_name: str, pretrained: bool = True):
        """Load DistilBert model with default settings."""
        if pretrained:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, output_hidden_states=True
            )
        else:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
            self.model = AutoModelForCausalLM.from_config(config)

        # Freeze all parameters initially if pretrained, otherwise keep them trainable
        for param in self.model.parameters():
            param.requires_grad = not pretrained

    def apply_lora(self, num_layers: int = 3):
        """Apply LoRA to DistilBert attention layers."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before applying LoRA.")
        if num_layers == 0:
            logger.info("No LoRA layers requested.")
            return

        layers = self.model.transformer.h
        total_layers = len(layers)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers for LoRA, but model has {total_layers}. Using {total_layers}."
            )
            num_layers = total_layers

        selected_layers = layers[-num_layers:]
        logger.info(f"Applying LoRA to {num_layers} of {total_layers} text layers")

        lora_config = LoraConfig(
            peft_type="feature_extraction",
            r=4,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="lora_only",
            init_lora_weights="pissa",
            target_modules=["c_attn"],
        )

        for layer in selected_layers:
            layer.attn.c_attn = get_peft_model(layer.attn.c_attn, lora_config)
            # Enable gradients for LoRA parameters
            for name, param in layer.named_parameters():
                if "lora" in name.lower():
                    param.requires_grad = True

    def unfreeze_layers(self, num_layers: int = 0):
        """Unfreeze the last N layers of DistilBERT for direct fine-tuning."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before unfreezing layers.")
        if num_layers == 0:
            return

        layers = self.model.transformer.h
        total_layers = len(layers)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers to unfreeze, but model has {total_layers}. Unfreezing all {total_layers}."
            )
            num_layers = total_layers

        selected_layers = layers[-num_layers:]
        logger.info(f"Unfreezing internal weights of the last {num_layers} of {total_layers} text layers")

        for layer in selected_layers:
            for param in layer.parameters():
                param.requires_grad = True


class Phi15ModelHandler(TextModelHandler):
    """Handles microsoft/phi-1_5 models."""

    def load_model(self, model_name: str, pretrained: bool = True):
        """Load Phi-1.5 model with default settings and store as self.model."""
        if pretrained:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, output_hidden_states=True
            )
        else:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
            self.model = AutoModelForCausalLM.from_config(config)

        self.model.config.gradient_checkpointing = True

        # Freeze all parameters initially if pretrained, otherwise keep them trainable
        for param in self.model.parameters():
            param.requires_grad = not pretrained

    def apply_lora(self, num_layers: int = 3):
        """Apply LoRA to Phi-1.5 attention layers of self.model."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before applying LoRA.")

        if num_layers == 0:
            logger.info("No LoRA layers requested.")
            return

        layers = self.model.model.layers
        total_layers = len(layers)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers for LoRA, but model has {total_layers}. Using {total_layers}."
            )
            num_layers = total_layers

        selected_layers = layers[-num_layers:]
        logger.info(f"Applying LoRA to {num_layers} of {total_layers} text layers")

        lora_config = LoraConfig(
            peft_type="feature_extraction",
            r=4,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="lora_only",
            init_lora_weights="pissa",
            target_modules=["q_proj", "v_proj"],
        )

        for layer in selected_layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn = get_peft_model(layer.self_attn, lora_config)
                # Enable gradients for LoRA parameters
                for name, param in layer.named_parameters():
                    if "lora" in name.lower():
                        param.requires_grad = True
            else:
                logger.warning(
                    f"Layer does not have self_attn. Skipping LoRA injection."
                )

    def unfreeze_layers(self, num_layers: int = 0):
        """Unfreeze the last N layers of Phi-1.5 for direct fine-tuning."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before unfreezing layers.")
        if num_layers == 0:
            return

        layers = self.model.model.layers
        total_layers = len(layers)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers to unfreeze, but model has {total_layers}. Unfreezing all {total_layers}."
            )
            num_layers = total_layers

        selected_layers = layers[-num_layers:]
        logger.info(f"Unfreezing internal weights of the last {num_layers} of {total_layers} text layers")

        for layer in selected_layers:
            for param in layer.parameters():
                param.requires_grad = True

    def get_embedding(self, model_output) -> torch.Tensor:
        """Averages the last two hidden states."""
        if (
            len(model_output.hidden_states) > 1
            and model_output.hidden_states[-1].shape
            == model_output.hidden_states[-2].shape
        ):
            embedding = torch.mean(torch.stack(model_output.hidden_states[-2:]), dim=0)
        else:
            embedding = model_output.last_hidden_state
        return embedding


class TextModelFactory:
    """Factory class for creating text model handlers."""

    _handlers = {
        "bert-base-cased": BertModelHandler,
        "bert-base-uncased": BertModelHandler,
        "meta-llama/Llama-3.1-8B": LlamaModelHandler,
        "microsoft/deberta-v3-base": DebertaV3ModelHandler,
        "microsoft/phi-1_5": Phi15ModelHandler,
    }

    @classmethod
    def create_handler(cls, model_name: str) -> TextModelHandler:
        """Create and return the appropriate text model handler."""
        handler_class = cls._handlers.get(model_name)
        if handler_class is None:
            raise ValueError(f"Unsupported text model: {model_name}")

        # return inited handler
        return handler_class()

    @classmethod
    def get_supported_models(cls) -> List[str]:
        """Return list of supported text models."""
        return list(cls._handlers.keys())
