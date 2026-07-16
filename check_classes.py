from torchvision import datasets

dataset = datasets.ImageFolder("food_dataset/train")

print(dataset.class_to_idx)