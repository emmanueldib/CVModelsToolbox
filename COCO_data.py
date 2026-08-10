from datasets import load_dataset
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms



CATEGORIES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
SIZE=224

train_tf=transforms.Compose([
    transforms.RandomResizedCrop(SIZE, scale=(0.5,1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    NORM
])


test_tf=transforms.Compose([
    transforms.Resize(int(SIZE*1.14)),
    transforms.CenterCrop(SIZE),
    transforms.ToTensor(),
    NORM
])



class CocoDataset(Dataset):
    def __init__(self, hf_split, num_classes=80, transform=None):
        self.hf=hf_split
        self.num_classes=num_classes
        self.transform=transform
        

    def __len__(self):
        return len(self.hf)

    def __getitem__(self, i):
        row=self.hf[i]
        img=row["image"].convert("RGB")
        if self.transform:
            img=self.transform(img)
        y=torch.zeros(self.num_classes)
        for j in row["objects"]["category"]:
            y[j]=1.0
        return img, y
    

def MakeDataLoaders(batch_size=64,num_workers=8):
    ds=load_dataset("detection-datasets/coco")

    train_ds=CocoDataset(ds["train"],transform=train_tf)
    test_ds=CocoDataset(ds["val"],transform=test_tf)

    train_loader=DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    test_loader=DataLoader(test_ds,batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, test_loader




