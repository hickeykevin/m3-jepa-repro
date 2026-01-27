import torch
import lightning.pytorch as pl
import matplotlib.pyplot as plt
import numpy as np
import umap
from sklearn.manifold import TSNE
from typing import Optional, Literal, List
import os

from src.utils import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

class EmbeddingVisualizationCallback(pl.Callback):
    """
    Callback to perform UMAP/t-SNE visualization of image embeddings at the start of training.
    Specifically designed for CheXpert or multi-label medical datasets.
    """
    def __init__(
        self,
        num_samples: int = 1000,
        viz_type: Literal["umap", "tsne"] = "umap",
        label_names: List[str] = None,
        color_by_label: Union[str, List[str]] = "Cardiomegaly",
        plot_save_path: str = "notebooks/initial_embedding_viz.png",
    ):
        super().__init__()
        self.num_samples = num_samples
        self.viz_type = viz_type
        self.color_by_label = color_by_label
        self.plot_save_path = plot_save_path
        
        if label_names is None:
            self.label_names = [
                "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", 
                "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis", 
                "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"
            ]
        else:
            self.label_names = label_names

    def on_train_start(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return

        log.info(f"Generating {self.viz_type} visualization of image embeddings...")
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.plot_save_path), exist_ok=True)
        
        # 1. Collect embeddings and labels
        # Assuming the datamodule has a train_dataloader
        dataloader = trainer.train_dataloader
        if dataloader is None:
            log.warning("Train dataloader not found. Skipping visualization.")
            return
            
        all_embeddings = []
        all_labels = []
        
        pl_module.eval()
        count = 0
        device = pl_module.device
        
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, dict) and "images" in batch:
                    images = batch["images"].to(device)
                    # For CheXpert, it's 'labels'
                    labels = batch.get("labels", None)
                else:
                    # Fallback for other data structures if needed
                    continue
                
                # Get embeddings from vision encoder via the handler
                # pl_module.model is M3Jepa or MaskedM3Jepa
                vision_model = pl_module.model.image_handler.model
                output = vision_model(images)
                
                # Use handler to get the base embedding
                emb = pl_module.model.image_handler.get_embedding(output)
                
                # If it's a sequence (e.g. ViT), take the CLS token (index 0)
                if emb.ndim == 3:
                    emb = emb[:, 0, :]
                
                all_embeddings.append(emb.cpu().numpy())
                if labels is not None:
                    all_labels.append(labels.cpu().numpy())
                
                count += images.shape[0]
                if count >= self.num_samples:
                    break
        
        pl_module.train()
        
        if not all_embeddings:
            log.warning("No embeddings collected. Skipping visualization.")
            return

        embeddings = np.concatenate(all_embeddings, axis=0)[:self.num_samples]
        
        # 2. Dimensionality Reduction
        if self.viz_type == "umap":
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine')
        else:
            reducer = TSNE(n_components=2, perplexity=30)
            
        proj = reducer.fit_transform(embeddings)
        
        # 3. Plotting
        plt.figure(figsize=(10, 8))
        
        if all_labels:
            labels = np.concatenate(all_labels, axis=0)[:self.num_samples]
            
            if isinstance(self.color_by_label, str):
                # Single label visualization
                if self.color_by_label in self.label_names:
                    label_idx = self.label_names.index(self.color_by_label)
                    colors = labels[:, label_idx]
                    label_name = self.color_by_label
                else:
                    colors = labels.mean(axis=1)
                    label_name = "Avg Labels"
                
                scatter = plt.scatter(proj[:, 0], proj[:, 1], c=colors, cmap='viridis', s=10, alpha=0.6)
                plt.colorbar(scatter, label=f"Presence of {label_name}")
            
            elif isinstance(self.color_by_label, list):
                # Multi-label bitmask categorization for any 'k' labels
                target_labels = self.color_by_label
                idxs = [self.label_names.index(l) for l in target_labels if l in self.label_names]
                valid_labels = [l for l in target_labels if l in self.label_names]
                
                if idxs:
                    # Create bitmask: each label is a power of 2
                    # mask = sum( (label > 0.5) * 2^i )
                    binary_labels = (labels[:, idxs] > 0.5).astype(int)
                    powers_of_2 = 2**np.arange(len(idxs))
                    bitmasks = (binary_labels * powers_of_2).sum(axis=1)
                    
                    unique_masks = np.unique(bitmasks)
                    # Use a large categorical colormap
                    cmap = plt.get_cmap('tab20')
                    
                    for i, mask_val in enumerate(unique_masks):
                        mask_bool = bitmasks == mask_val
                        
                        # Generate label name from active bits
                        active_bits = []
                        for bit_idx, label_name in enumerate(valid_labels):
                            if (mask_val >> bit_idx) & 1:
                                active_bits.append(label_name)
                        
                        display_name = " + ".join(active_bits) if active_bits else "None"
                        
                        plt.scatter(
                            proj[mask_bool, 0], proj[mask_bool, 1], 
                            color=cmap(i % 20), 
                            label=display_name, 
                            s=15, 
                            alpha=0.8 if mask_val > 0 else 0.3, # Dim "None" category
                            edgecolors="white" if mask_val > 0 else "none",
                            linewidth=0.5
                        )
                    
                    # Move legend outside if there are many categories
                    if len(unique_masks) > 5:
                        plt.legend(title="Combinations", bbox_to_anchor=(1.05, 1), loc='upper left')
                    else:
                        plt.legend(title="Combinations")
                        
                    label_name = ", ".join(valid_labels)
                else:
                    plt.scatter(proj[:, 0], proj[:, 1], s=10, alpha=0.6)
                    label_name = "Unlabeled"
        else:
            plt.scatter(proj[:, 0], proj[:, 1], s=10, alpha=0.6)
            label_name = "Unlabeled"
            
        plt.title(f"{self.viz_type.upper()} of Image Embeddings (Colored by {label_name})")
        plt.xlabel(f"{self.viz_type} 1")
        plt.ylabel(f"{self.viz_type} 2")
        
        # 4. Save and Log
        plt.tight_layout()
        plt.savefig(self.plot_save_path)
        
        # Log to WandB if available
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({"initial_embedding_viz": wandb.Image(self.plot_save_path)})
        except ImportError:
            pass
            
        plt.close()
        log.info(f"Visualization saved to {self.plot_save_path}")
