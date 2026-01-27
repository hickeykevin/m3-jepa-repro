import abc
from typing import Callable, List, override, Optional

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoModelForCausalLM

from src.utils import RankedLogger

logger = RankedLogger(__name__)
import PIL
from torchvision.transforms import v2 as T


# Abstract Base Classes
class VisionModelHandler(nn.Module, abc.ABC):
    """Abstract base class for handling different vision models and applying LoRA."""

    def __init__(self):
        super().__init__()
        self.model = None
        self.optimizer: Optional[torch.optim.Optimizer] = None



    @abc.abstractmethod
    def load_model(self, model_name: str, pretrained: bool = True):
        """Load the vision model and store as self.model."""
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

    @abc.abstractmethod
    def load_preprocessor(
        self, model_name: str, return_preprocessor: bool = False, image_size: Optional[int] = None
    ) -> None | Callable[[PIL.Image.Image], torch.Tensor]:
        """Returns a callable that preprocesses a PIL image and returns a tensor suitable for the model."""
        pass

    @abc.abstractmethod
    def process_image(self, image: PIL.Image.Image) -> torch.Tensor:
        """Preprocess a PIL image and return a tensor suitable for the model."""
        pass


class ResnetModelHandler(VisionModelHandler):
    """Handles microsoft/resnet-18 models."""

    def load_model(self, model_name: str, pretrained: bool = True):
        """Load ResNet-18 model with default settings and store as self.model."""
        if pretrained:
            self.model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        else:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
            self.model = AutoModel.from_config(config)

        self.model.config.gradient_checkpointing = True

        # Freeze all parameters initially if pretrained, otherwise keep them trainable
        for param in self.model.parameters():
            param.requires_grad = not pretrained

        self.model.config.hidden_size = self.model.config.hidden_sizes[
            -1
        ]  # Need to specify this key for consistency

    def load_preprocessor(self, model_name: str, return_preprocessor: bool, image_size: Optional[int] = None) -> None | T.Compose:
        """Load ResNet-18 preprocessor with default settings and store as self.preprocessor."""
        size = image_size if image_size is not None else 224
        self.preprocessor = T.Compose(
            [
                T.Resize(size),
                T.CenterCrop(size),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        if return_preprocessor:
            return self.preprocessor

    def process_image(self, image: PIL.Image.Image) -> torch.Tensor:
        """Preprocess a PIL image and return a tensor suitable for the model."""
        return self.preprocessor(image)

    def apply_lora(self, num_layers: int = 2):
        """Apply LoRA to ResNet-18 convolutional layers in the last stages of self.model."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before applying LoRA.")
        if num_layers == 0:
            logger.info("No LoRA layers requested.")
            return

        stages = self.model.encoder.stages
        total_stages = len(stages)

        if num_layers > total_stages:
            logger.warning(
                f"Requested {num_layers} stages for LoRA, but model has {total_stages}. Using {total_stages}."
            )
            num_layers = total_stages

        logger.info(
            f"Applying LoRA to the blocks within the last {num_layers} of {total_stages} ResNet stages."
        )

        lora_config = LoraConfig(
            peft_type="feature_extraction",
            r=4,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="lora_only",
            init_lora_weights="gaussian",
            target_modules=[
                "convolution",
            ],  # Target convolutional layers in ResNet blocks
        )

        for stage in stages[-num_layers:]:
            for i in range(len(stage.layers)):
                stage.layers[i] = get_peft_model(stage.layers[i], lora_config)

        # Enable gradients for only LoRA parameters
        for name, param in self.model.named_parameters():
            if "lora" in name.lower():
                param.requires_grad = True

    def unfreeze_layers(self, num_layers: int = 0):
        """Unfreeze the last N stages of ResNet-18 for direct fine-tuning."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before unfreezing layers.")
        if num_layers == 0:
            return

        stages = self.model.encoder.stages
        total_stages = len(stages)

        if num_layers > total_stages:
            logger.warning(
                f"Requested {num_layers} stages to unfreeze, but model has {total_stages}. Unfreezing all {total_stages}."
            )
            num_layers = total_stages

        logger.info(f"Unfreezing the last {num_layers} of {total_stages} ResNet stages.")

        for stage in stages[-num_layers:]:
            for param in stage.parameters():
                param.requires_grad = True

    def get_embedding(self, model_output) -> torch.Tensor:
        """Extract and process embeddings from the ResNet model's output."""
        embedding = model_output.hidden_states[-1]
        # Reshape from (batch, channels, height, width) to (batch, seq_len, hidden_dim)
        embedding = embedding.view(embedding.size(0), embedding.size(1), -1).transpose(
            1, 2
        )
        return embedding


class DinoV2ModelHandler(VisionModelHandler):
    """Handles facebook/dinov2-{size} models."""

    def load_model(self, model_name: str, pretrained: bool = True):
        from transformers import AutoModel, AutoConfig

        """Load DinoV2 model with default settings and store as self.model."""
        if pretrained:
            self.model = AutoModel.from_pretrained(model_name)
        else:
            config = AutoConfig.from_pretrained(model_name)
            self.model = AutoModel.from_config(config)

        self.model.config.gradient_checkpointing = True

        # Freeze all parameters initially if pretrained, otherwise keep them trainable
        for param in self.model.parameters():
            param.requires_grad = not pretrained
            
        # Wrap the model to handle resizing
        self.model = DinoV2ModelWrapper(self.model)

    def load_preprocessor(self, model_name: str, return_preprocessor: bool = False, image_size: Optional[int] = None):
        from transformers import AutoProcessor

        """Load DinoV2 preprocessor with default settings and store as self.preprocessor."""
        self.preprocessor = AutoProcessor.from_pretrained(model_name)
        if image_size is not None:
            self.preprocessor.size = {"height": image_size, "width": image_size}
            self.preprocessor.crop_size = {"height": image_size, "width": image_size}
            
        if return_preprocessor:
            return self.preprocessor

    def apply_lora(self, num_layers: int = 1):
        """Apply LoRA to DinoV2 attention layers of self.model."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before applying LoRA.")

        if num_layers == 0:
            logger.info("No LoRA layers requested.")
            return

        total_layers = len(self.model.encoder.layer)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers for LoRA, but model has {total_layers}. Using {total_layers}."
            )
            num_layers = total_layers

        selected_layers = self.model.encoder.layer[-num_layers:]
        logger.info(f"Applying LoRA to {num_layers} of {total_layers} vision layers")

        lora_config = LoraConfig(
            peft_type="feature_extraction",
            r=4,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="lora_only",
            init_lora_weights="pissa",
            target_modules=["query", "value"],
        )

        for layer in selected_layers:
            layer.attention.attention = get_peft_model(
                layer.attention.attention, lora_config
            )
            # Enable gradients for LoRA parameters
            for name, param in layer.named_parameters():
                if "lora" in name.lower():
                    param.requires_grad = True

    def unfreeze_layers(self, num_layers: int = 0):
        """Unfreeze the last N layers of DinoV2 for direct fine-tuning."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before unfreezing layers.")
        if num_layers == 0:
            return

        total_layers = len(self.model.encoder.layer)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers to unfreeze, but model has {total_layers}. Unfreezing all {total_layers}."
            )
            num_layers = total_layers

        selected_layers = self.model.encoder.layer[-num_layers:]
        logger.info(f"Unfreezing internal weights of the last {num_layers} of {total_layers} vision layers")

        for layer in selected_layers:
            for param in layer.parameters():
                param.requires_grad = True

    def get_embedding(self, model_output) -> torch.Tensor:
        """Extract and process embeddings from the DinoV2 model's output."""
        # Average the last two hidden states for a richer representation

        embedding = model_output.last_hidden_state
        return embedding

    def process_image(self, pil_image):
        # If image is already at target resolution (e.g. via torchvision), skip the HF resize
        do_resize = True
        if hasattr(self, "preprocessor") and hasattr(self.preprocessor, "size"):
            size = self.preprocessor.size
            target_h = size.get("height") if isinstance(size, dict) else size
            target_w = size.get("width") if isinstance(size, dict) else size
            if pil_image.size == (target_w, target_h):
                do_resize = False

        processed = self.preprocessor(images=pil_image, do_resize=do_resize, return_tensors="pt")
        return processed["pixel_values"].squeeze(0)


class DinoV2ModelWrapper(nn.Module):
    """Wrapper for DinoV2Model to enable position embedding interpolation by default."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    @property
    def config(self):
        return self.model.config

    def forward(self, pixel_values, **kwargs):
        # DinoV2 supports interpolate_pos_encoding in its forward method
        return self.model(
            pixel_values=pixel_values, interpolate_pos_encoding=True, **kwargs
        )

    def named_parameters(self, prefix="", recurse=True):
        return self.model.named_parameters(prefix=prefix, recurse=recurse)

    def parameters(self, recurse=True):
        return self.model.parameters(recurse=recurse)

    @property
    def encoder(self):
        return self.model.encoder


class ViTModelWrapper(nn.Module):
    """Wrapper for ViTModel to enable position embedding interpolation by default."""
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    @property
    def config(self):
        return self.model.config

    @property
    def encoder(self):
        return self.model.encoder

    @property
    def embeddings(self):
        return self.model.embeddings

    def forward(self, pixel_values, **kwargs):
        # Enable interpolation of position embeddings for variable image sizes
        return self.model(pixel_values=pixel_values, interpolate_pos_encoding=True, **kwargs)

    def named_parameters(self, prefix='', recurse=True):
        return self.model.named_parameters(prefix=prefix, recurse=recurse)

    def parameters(self, recurse=True):
        return self.model.parameters(recurse=recurse)


class ViTModelHandler(VisionModelHandler):
    """Handles google/vit-{size} models."""

    def load_model(self, model_name: str, pretrained: bool = True):
        """Load ViT model with default settings and store as self.model."""
        if pretrained:
            base_model = AutoModel.from_pretrained(model_name)
        else:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name)
            base_model = AutoModel.from_config(config)

        base_model.config.gradient_checkpointing = True

        # Freeze all parameters initially if pretrained, otherwise keep them trainable
        for param in base_model.parameters():
            param.requires_grad = not pretrained
            
        # Wrap the model to handle resizing
        self.model = ViTModelWrapper(base_model)

    def load_preprocessor(self, model_name: str, return_preprocessor: bool = False, image_size: Optional[int] = None):
        from transformers import AutoImageProcessor

        """Load ViT preprocessor with default settings and store as self.preprocessor."""
        self.preprocessor = AutoImageProcessor.from_pretrained(model_name)
        
        if image_size is not None:
            if hasattr(self.preprocessor, "size"):
                self.preprocessor.size = {"height": image_size, "width": image_size}
            if hasattr(self.preprocessor, "crop_size"):
                self.preprocessor.crop_size = {"height": image_size, "width": image_size}

        if return_preprocessor:
            return self.preprocessor

    def apply_lora(self, num_layers: int = 1):
        """Apply LoRA to ViT attention layers of self.model."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before applying LoRA.")

        if num_layers == 0:
            logger.info("No LoRA layers requested.")
            return

        # Access the underlying model's encoder
        total_layers = len(self.model.encoder.layer)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers for LoRA, but model has {total_layers}. Using {total_layers}."
            )
            num_layers = total_layers

        selected_layers = self.model.encoder.layer[-num_layers:]
        logger.info(f"Applying LoRA to {num_layers} of {total_layers} vision layers")

        lora_config = LoraConfig(
            peft_type="feature_extraction",
            r=4,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="lora_only",
            init_lora_weights="pissa",
            target_modules=["query", "value"],
        )

        for layer in selected_layers:
            layer.attention.attention = get_peft_model(
                layer.attention.attention, lora_config
            )
            # Enable gradients for LoRA parameters
            for name, param in layer.named_parameters():
                if "lora" in name.lower():
                    param.requires_grad = True

    def unfreeze_layers(self, num_layers: int = 0):
        """Unfreeze the last N layers of ViT for direct fine-tuning."""
        if self.model is None:
            raise RuntimeError("Model must be loaded before unfreezing layers.")
        if num_layers == 0:
            return

        total_layers = len(self.model.encoder.layer)
        if num_layers > total_layers:
            logger.warning(
                f"Requested {num_layers} layers to unfreeze, but model has {total_layers}. Unfreezing all {total_layers}."
            )
            num_layers = total_layers

        selected_layers = self.model.encoder.layer[-num_layers:]
        logger.info(f"Unfreezing internal weights of the last {num_layers} of {total_layers} vision layers")

        for layer in selected_layers:
            for param in layer.parameters():
                param.requires_grad = True

    def get_embedding(self, model_output) -> torch.Tensor:
        """Extract and process embeddings from the ViT model's output."""
        embedding = model_output.last_hidden_state
        return embedding

    def process_image(self, pil_image):
        # If image is already at target resolution, skip the built-in HF resize
        do_resize = True
        if hasattr(self, "preprocessor") and hasattr(self.preprocessor, "size"):
            size = self.preprocessor.size
            target_h = size.get("height") if isinstance(size, dict) else size
            target_w = size.get("width") if isinstance(size, dict) else size
            if pil_image.size == (target_w, target_h):
                do_resize = False

        processed = self.preprocessor(images=pil_image, do_resize=do_resize, return_tensors="pt")
        return processed["pixel_values"].squeeze(0)


# Factory Classes
class VisionModelFactory:
    """Factory class for creating vision model handlers."""

    _handlers = {
        "microsoft/resnet-18": ResnetModelHandler,
        "microsoft/resnet-34": ResnetModelHandler,
        "microsoft/resnet-50": ResnetModelHandler,
        "facebook/dinov2-small": DinoV2ModelHandler,
        "facebook/dinov2-base": DinoV2ModelHandler,
        "facebook/dinov2-large": DinoV2ModelHandler,
        "facebook/dinov2-huge": DinoV2ModelHandler,
        "google/vit-tiny-patch16-224": ViTModelHandler,
        "google/vit-base-patch16-224-in21k": ViTModelHandler,
        "google/vit-base-patch16-224": ViTModelHandler,
        "google/vit-large-patch16-224-in21k": ViTModelHandler,
        "google/vit-large-patch16-224": ViTModelHandler,
    }

    @classmethod
    def create_handler(cls, model_name: str) -> VisionModelHandler:
        """Create and return the appropriate vision model handler."""
        handler_class = cls._handlers.get(model_name)
        if handler_class is None:
            # Fallback for other ViT models if they follow the naming convention or if the user provides a specific one not in the list but we want to try ViT handler
            if "vit" in model_name.lower() and "google" in model_name.lower():
                 return ViTModelHandler()
            
            raise ValueError(f"Unsupported vision model: {model_name}")
        return handler_class()

    @classmethod
    def get_supported_models(cls) -> List[str]:
        """Return list of supported vision models."""
        return list(cls._handlers.keys())
