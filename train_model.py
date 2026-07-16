from torchvision import datasets

train_dataset = datasets.ImageFolder(
    "food_dataset/train"
)

val_dataset = datasets.ImageFolder(
    "food_dataset/validation"
)

print("Training Images:", len(train_dataset))
print("Validation Images:", len(val_dataset))

print("\nClasses Found:")
print(train_dataset.classes)