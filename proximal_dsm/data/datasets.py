from typing import Tuple
import torch
from torch.utils.data import DataLoader
import torchvision as tv

def make_cifar10(batch_size:int, root:str='./data', num_workers:int=8) -> Tuple[DataLoader, DataLoader]:
    tf_train = tv.transforms.Compose([
        tv.transforms.RandomHorizontalFlip(),
        tv.transforms.ToTensor(),
        tv.transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5)),
    ])
    tf_test = tv.transforms.Compose([
        tv.transforms.ToTensor(),
        tv.transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5)),
    ])
    train = tv.datasets.CIFAR10(root=root, train=True, download=True, transform=tf_train)
    test  = tv.datasets.CIFAR10(root=root, train=False, download=True, transform=tf_test)
    return (DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers, pin_memory=True),
            DataLoader(test,  batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers, pin_memory=True))
