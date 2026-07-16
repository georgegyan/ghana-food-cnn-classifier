import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm

# Transform
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Validation dataset
val_dataset = datasets.ImageFolder(
    "food_dataset/validation",
    transform=val_transform
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False
)

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Model
model = timm.create_model(
    "efficientnet_b0",
    pretrained=False,
    num_classes=30
)

model.load_state_dict(
    torch.load(
        "ghana_food_model.pth",
        map_location=device
    )
)

model.to(device)
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print(f"Validation Accuracy: {accuracy:.2f}%")