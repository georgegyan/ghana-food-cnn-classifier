import torch
import timm
from PIL import Image
from torchvision import transforms, datasets
from food_labels import FOOD_LABELS

# Device
device = torch.device("cpu")

# Load model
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

model.eval()

# Load the same class mapping used during training
dataset = datasets.ImageFolder("food_dataset/train")

idx_to_folder = {
    v: int(k)
    for k, v in dataset.class_to_idx.items()
}

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Ask user for image path
image_path = input("Enter image path: ")

# Load image
image = Image.open(image_path).convert("RGB")

image_tensor = transform(image)
image_tensor = image_tensor.unsqueeze(0)

# Predict
with torch.no_grad():

    output = model(image_tensor)

    probabilities = torch.softmax(
        output,
        dim=1
    )

    confidence, predicted = torch.max(
        probabilities,
        1
    )

predicted_index = predicted.item()

# Convert model index back to original folder label
actual_label = idx_to_folder[predicted_index]

print("\nPrediction:")
print(FOOD_LABELS[actual_label])

print(
    f"Confidence: {confidence.item()*100:.2f}%"
)