import torch
from torch.utils.data import Dataset, DataLoader
from lightning import LightningDataModule
import random
import string

class FakeCOCODataset(Dataset):
    def __init__(self, num_samples=1000, image_size=(3, 512, 512), num_classes=80, max_boxes=10):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.max_boxes = max_boxes

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Random image
        image_size = tuple(self.image_size)
        image = torch.rand(image_size, dtype=torch.float32)
        # Random number of boxes
        n_boxes = random.randint(1, self.max_boxes)
        boxes = []
        for _ in range(n_boxes):
            x1, y1 = random.uniform(0, 400), random.uniform(0, 400)
            w, h = random.uniform(10, 100), random.uniform(10, 100)
            boxes.append([x1, y1, w, h])  # COCO format: [x, y, width, height]
        # Random categories
        categories = [random.randint(1, self.num_classes) for _ in range(n_boxes)]
        # Fake COCO-style annotation dict (no caption for detection)
        target = [{
            'bbox': box,
            'category_id': cat
        } for box, cat in zip(boxes, categories)]
        return image, target


def fake_coco_collate_fn(batch):
    images, targets = zip(*batch)
    images = torch.stack(images, dim=0)
    return images, list(targets)

class FakeCOCODataModule(LightningDataModule):
    def __init__(self, batch_size=8, num_workers=4, num_samples=1000, image_size=(3, 512, 512)):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.num_samples = num_samples
        self.image_size = image_size

    def setup(self, stage=None):
        self.data_train = FakeCOCODataset(self.num_samples, self.image_size)
        self.data_val = FakeCOCODataset(self.num_samples // 10, self.image_size)
        self.data_test = FakeCOCODataset(self.num_samples // 10, self.image_size)

    def train_dataloader(self):
        return DataLoader(self.data_train, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=True, collate_fn=fake_coco_collate_fn)

    def val_dataloader(self):
        return DataLoader(self.data_val, batch_size=self.batch_size, num_workers=self.num_workers, collate_fn=fake_coco_collate_fn)

    def test_dataloader(self):
        return DataLoader(self.data_test, batch_size=self.batch_size, num_workers=self.num_workers, collate_fn=fake_coco_collate_fn)

if __name__ == "__main__":
    dm = FakeCOCODataModule()
    dm.setup()
    loader = dm.train_dataloader()
    for images, targets in loader:
        print("Batch images shape:", images.shape)
        print("Batch targets example:", targets[0])
        break
