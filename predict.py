import argparse
import torch
from PIL import Image
from torchvision import transforms

from models.efficientnet import create_model

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = create_model()
model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location=device,
        weights_only=True
    )
)
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True)
args = parser.parse_args()

image = Image.open(args.image)
image = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(image)
    probability = torch.softmax(output, dim=1)
    confidence, prediction = torch.max(probability, 1)

classes = ["Normal", "Tumor"]

print("\nPrediction :", classes[prediction.item()])
print("Confidence :", round(confidence.item() * 100, 2), "%")
