import itertools
import random
from typing import List, Dict, Any
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset, DataLoader
import lightning.pytorch as pl
import numpy as np

SHAPES = [
    "square",
    "oval",
    "triangle",
    "star",
    "pentagon",
    "hexagon",
    "heart",
    "rectangle",
]
SHAPE_COLORS = [
    "red",
    "blue",
    "green",
    "purple",
    "pink",
    "teal",
    "gold",
    "navy",
    "orange",
    "cyan",
]
COLOR_MAP = {
    "red": (255, 0, 0),
    "blue": (0, 0, 255),
    "green": (0, 255, 0),
    "purple": (128, 0, 128),
    "pink": (255, 105, 180),
    "teal": (0, 128, 128),
    "gold": (255, 215, 0),
    "navy": (0, 0, 128),
    "orange": (255, 140, 0),
    "cyan": (0, 255, 255),
}

BACKGROUND_COLORS = ["black", "white", "yellow", "brown", "lightgray", "darkgray"]
BACKGROUND_MAP = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "yellow": (255, 255, 0),
    "brown": (139, 69, 19),
    "lightgray": (211, 211, 211),
    "darkgray": (64, 64, 64),
}

IMG_SIZE = 192
SHAPE_SIZE = IMG_SIZE // 4


# Four fixed positions, spaced away from the border
# Nine fixed positions, centered in 3x3 grid sections
GRID_POSITIONS = [
    # Upper Row
    (32, 32),   # Upper Left
    (96, 32),   # Upper Center
    (160, 32),  # Upper Right
    # Middle Row
    (32, 96),   # Middle Left
    (96, 96),   # Middle Center
    (160, 96),  # Middle Right
    # Lower Row
    (32, 160),  # Lower Left
    (96, 160),  # Lower Center
    (160, 160), # Lower Right
]


def position_to_region(center):
    x, y = center
    
    # Determine vertical position (y)
    if y < IMG_SIZE // 3:
        v_pos = "upper"
    elif y < 2 * IMG_SIZE // 3:
        v_pos = "middle"
    else:
        v_pos = "lower"
        
    # Determine horizontal position (x)
    if x < IMG_SIZE // 3:
        h_pos = "left"
    elif x < 2 * IMG_SIZE // 3:
        h_pos = "center"
    else:
        h_pos = "right"
        
    return v_pos, h_pos


def draw_shape(draw: ImageDraw.Draw, shape: str, color: str, center: tuple):
    x, y = center
    size = SHAPE_SIZE
    if shape == "square":
        draw.rectangle(
            [x - size // 2, y - size // 2, x + size // 2, y + size // 2],
            fill=COLOR_MAP[color],
        )
    elif shape == "rectangle":
        # Rectangle: wider than square
        draw.rectangle(
            [x - size // 2, y - size // 4, x + size // 2, y + size // 4],
            fill=COLOR_MAP[color],
        )

    elif shape == "oval":
        draw.ellipse(
            [x - size // 2, y - size // 3, x + size // 2, y + size // 3],
            fill=COLOR_MAP[color],
        )
    elif shape == "triangle":
        points = [
            (x, y - size // 2),
            (x - size // 2, y + size // 2),
            (x + size // 2, y + size // 2),
        ]
        draw.polygon(points, fill=COLOR_MAP[color])
    elif shape == "star":
        # Simple 4-pointed star
        points = []
        for i in range(8):
            angle = i * np.pi / 4
            r = size // 2 if i % 2 == 0 else size // 4
            px = x + r * np.cos(angle)
            py = y + r * np.sin(angle)
            points.append((px, py))
        draw.polygon(points, fill=COLOR_MAP[color])
    elif shape == "pentagon":
        points = []
        for i in range(5):
            angle = i * 2 * np.pi / 5 - np.pi / 2
            px = x + (size // 2) * np.cos(angle)
            py = y + (size // 2) * np.sin(angle)
            points.append((px, py))
        draw.polygon(points, fill=COLOR_MAP[color])
    elif shape == "hexagon":
        points = []
        for i in range(6):
            angle = i * 2 * np.pi / 6 - np.pi / 2
            px = x + (size // 2) * np.cos(angle)
            py = y + (size // 2) * np.sin(angle)
            points.append((px, py))
        draw.polygon(points, fill=COLOR_MAP[color])
    elif shape == "heart":
        # Heart shape: two circles and a triangle/polygon
        top_offset = size // 4
        left_circle = [
            x - top_offset - size // 4,
            y - top_offset,
            x - top_offset + size // 4,
            y + top_offset,
        ]
        right_circle = [
            x + top_offset - size // 4,
            y - top_offset,
            x + top_offset + size // 4,
            y + top_offset,
        ]
        triangle = [
            (x - size // 2, y),
            (x, y + size // 2),
            (x + size // 2, y),
        ]
        draw.ellipse(left_circle, fill=COLOR_MAP[color])
        draw.ellipse(right_circle, fill=COLOR_MAP[color])
        draw.polygon(triangle, fill=COLOR_MAP[color])


class SyntheticShapesDataset(Dataset):
    def __init__(self, indices: List[int], image_encoder_name: str):
        # Only allow combinations where shape and background colors are different
        all_combos = [
            (shape, shape_color, center, bg_color)
            for shape in SHAPES
            for shape_color in SHAPE_COLORS
            for center in GRID_POSITIONS
            for bg_color in BACKGROUND_COLORS
            if shape_color != bg_color
        ]
        self.combinations = [all_combos[i] for i in indices]
        self.indices = list(range(len(self.combinations)))
        
        from src.models.m3_jepa.vision_handlers import VisionModelFactory
        self.vision_model = VisionModelFactory.create_handler(model_name=image_encoder_name)
        self.vision_model.load_preprocessor(model_name=image_encoder_name, return_preprocessor=False)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        shape, color, center, background = self.combinations[self.indices[idx]]
        img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), BACKGROUND_MAP[background])
        draw = ImageDraw.Draw(img)
        draw_shape(draw, shape, color, center)
        region_name = position_to_region(center)
        caption = (
            f"the image is a {color} colored {shape} with a {background} background, "
            f"in the {region_name[0]} {region_name[1]} section"
        )
        img_tensor = self.vision_model.process_image(img)
        return {"images": img_tensor, "captions": caption}


class SyntheticShapesDataModule(pl.LightningDataModule):
    def __init__(
        self,
        image_encoder_name: str = "facebook/dinov2-small",
        batch_size=32,
        num_workers=1,
        train_val_test_split: list[float] = [0.8, 0.1, 0.1],
        overfit: bool = False,
        **kwargs,  
    ):
        super().__init__()
        self.image_encoder_name = image_encoder_name
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.overfit = overfit
        # Generate all valid combinations
        all_combos = [
            (shape, shape_color, center, bg_color)
            for shape in SHAPES
            for shape_color in SHAPE_COLORS
            for center in GRID_POSITIONS
            for bg_color in BACKGROUND_COLORS
            if shape_color != bg_color
        ]
        self.num_samples = len(all_combos)
        indices = list(range(self.num_samples))
        random.shuffle(indices)

        split1 = int(train_val_test_split[0] * self.num_samples)
        split2 = int(split1 + train_val_test_split[1] * self.num_samples)
        self.train_indices = indices[:split1]
        self.val_indices = indices[split1:split2]
        self.test_indices = indices[split2:]

    def setup(self, stage=None):
        self.train_dataset = SyntheticShapesDataset(self.train_indices, self.image_encoder_name)
        self.val_dataset = SyntheticShapesDataset(self.val_indices, self.image_encoder_name)
        self.test_dataset = SyntheticShapesDataset(self.test_indices, self.image_encoder_name)

    def train_dataloader(self):
        if self.overfit:
            shuffle = False
        else:
            shuffle = True
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        if self.overfit:
            return self.train_dataloader()
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )


# if __name__ == "__main__":
#     dm = SyntheticShapesDataModule(batch_size=16)
#     dm.setup()
#     train_loader = dm.train_dataloader()
#     val_loader = dm.val_dataloader()
#     test_loader = dm.test_dataloader()

#     for batch in train_loader:
#         images = batch["image"]
#         captions = batch["caption"]
#         print(images.shape, captions)
#         import torchvision

#         # make grid with spacing
#         torchvision.utils.save_image(images, "images.png", nrow=4, padding=2)
#         break
