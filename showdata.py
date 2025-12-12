from data import *
import numpy as np
import matplotlib.pyplot as plt


def denormalize(img):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = img.numpy().transpose(1, 2, 0)
    img = img * std + mean
    return np.clip(img, 0, 1)

def show_samples(dataloader, n=12):
    images, labels = next(iter(dataloader))

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.imshow(denormalize(images[i]))
            ax.set_title(f'Label: {labels[i].item()}')
        ax.axis('off')
    plt.tight_layout()
    plt.show()

def show_test(dataloader, n=12):
    images = next(iter(dataloader))

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.imshow(denormalize(images[i]))
        ax.axis('off')
    plt.tight_layout()
    plt.show()

show_samples(datatrain)
show_test(datatest)