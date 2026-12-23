개와 고양이 사진을 품종별로 분류하는 Oxford-IIIT Pet 데이터에 CNN 분류기 적용


1. 환경 준비

import matplotlib.pyplot as plt
import torch
import torch.nn as nn 
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

device = torch.device("cuda" if torch.cudais_available() else "cpu")
print(f"사용 장치: {device}")


2. 데이터 준비

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    ),
])

full_train_set = datasets.OxfordIIITPet(
    root="./data", split="trainval", download=True, transform=transform
)
full_test_set = datasets.OxfordIIITPet(
    root="./data", split="test", download=True, transform=transform
)

print(f"학습 데이터: {len(full_train_set)}장")
print(f"테스트 데이터: {len(full_test_set)}장")
print(f"품종 수: {len(full_train_set.classes)}")
print("이미지 모양:", full_train_set[0][0].shape)

target_classes = [
    "Abyssinian", "Bengal", "Persian", "Russian Blue", "Sphynx",
    "Beagle", "Boxer", "Pomeranian", "Pug", "Samoyed",
]


class PetSubset(Dataset):
    def __init__(self, base, class_names):
        self.base = base
        /원래 라벨을 0 부터 시작하는 새 라벨로 바꾸는 표
        new_label = {
            base.class_to_idx[name]: i for i, name in enumerate(class_names)
        }
        # 고른 품종에 속하는 사진의 위치와 새 라벨
        self.indices = []
        self.labels = []
        for i, label in enumerate(base._labels):
            if label in new_label:
                self.indices.append(i)
                self.labels.append(new_label[label])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, _ = self.base[self.indices[idx]]
        return image, self.labels[idx]


train_set = PetSubset(full_train_set, target_classes)
test_set = PetSubset(full_test_set, target_classes)
class_names = target_classes

print(f"학습 데이터: {len(train_set)}장")
print(f"테스트 데이터: {len(test_set)}장")


mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

fig, axes = plt.subplots(2, 5, figsize=(14, 6))
for ax, label in zip(axes.flat, range(10)):
    /품종마다 첫 번째 사진을 가져옴
    image, _ = train_set[train_set.labels.index(label)]
    /정규화를 되돌리고 (채널, 높이, 너비) 를 (높이, 너비, 채널) 로 바꿈
    ax.imshow((image * std + mean).permute(1, 2, 0).clamp(0, 1))
    ax.set_title(class_names[label])
    ax.axis("off")
plt.tight_layout()
plt.show()


// 학습용과 테스트용 데이터로더 생성(배치 사이즈 = 32, 학습용만 순서 섞음)

torch.manual_seed(0)

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

images, labels = next(iter(train_loader))
print("images:", images.shape)
print("labels:", labels[:8]



모델 생성

def conv_block(in_channels, out_channels):
    /Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d
    return nn.




















