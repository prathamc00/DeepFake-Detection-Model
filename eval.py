import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torchvision.models as models
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Same transform as training (without augmentation)
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

data = datasets.ImageFolder("dataset/train", transform=transform)
train_size = int(0.8 * len(data))
val_size = len(data) - train_size
_, val_data = torch.utils.data.random_split(
    data, [train_size, val_size], generator=torch.Generator().manual_seed(42)
)
val_loader = DataLoader(val_data, batch_size=16)

# Initialize ResNet18 (same architecture as training)
print("Initializing model...")
model = models.resnet18(weights=None) # No need to download again, we load state_dict

# Replace final layer
num_ftrs = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5), # Match training architecture
    nn.Linear(num_ftrs, 1),
    nn.Sigmoid()
)

model = model.to(device)

print("Loading weights...")
try:
    model.load_state_dict(torch.load("parthDeepfakeV1.pth"))
    print("Weights loaded successfully.")
except Exception as e:
    print(f"Error loading weights: {e}")
    exit()

model.eval()

correct = 0
total = 0

print("Starting evaluation...")
with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        outputs = model(imgs)
        preds = (outputs > 0.5).int().squeeze()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

print("Validation Accuracy:", correct/total)
