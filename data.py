import pandas as pd
from torch.utils.data import DataLoader, Dataset, random_split, Subset
from PIL import Image
import torchvision.transforms.v2 as T
import os


class Image_Dataset(Dataset):
    def __init__(self, path, transform=True, img_size=220):
        self.img_size = img_size

        img_dir = os.path.join(path, 'images')
        csv_path = os.path.join(path, 'solutions.csv')
        df = pd.read_csv(csv_path, index_col=0)
        self.filenames = [f"{idx}.jpg" for idx in df.index]
        self.labels = df['0.1'].astype(int).tolist()
        self.img_paths = [os.path.join(img_dir, fname) for fname in self.filenames]

        if transform:
            self.transform = T.Compose([
                T.RandomResizedCrop(size=self.img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(20),
                T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
                T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.2),
                T.RandomApply([T.RandomAdjustSharpness(sharpness_factor=2)], p=0.2),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = T.Compose([
                T.Resize((self.img_size, self.img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('RGB')
        img = self.transform(img)
        label = int(self.labels[idx])
        return img, label


train_dataset = Image_Dataset('dataset', transform=True)

dataset_size = len(train_dataset)
train_size = int(0.9 * dataset_size)
val_size = dataset_size - train_size
train_set, val_set = random_split(train_dataset, [train_size, val_size])

train_subset = Subset(train_dataset, train_set.indices)
val_subset = Subset(Image_Dataset('dataset', transform=False), val_set.indices)

datatrain = DataLoader(train_subset, batch_size=32,
                       num_workers=2, pin_memory=True, drop_last=True)

dataval = DataLoader(val_subset, batch_size=32, shuffle=False,
                     num_workers=2, pin_memory=True)
