import torch
from torchvision import datasets, transforms
import torchvision.models as models
from torch.utils.data import DataLoader
import torch.nn as nn
import matplotlib.pyplot as plt
import time
import copy

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Data Augmentation & Normalization
# ResNet expects 224x224 usually, but 128x128 can work. 
# Better to use 224 for ImageNet pretrained models if possible, but 
# let's stick to 128 for speed/memory unless accuracy is bad, 
# OR switch to 224 to match standard ResNet input.
# Sidenote: ResNet standard is 224. Let's try to bump to 224 for better feature usage.
# However, user's previous code used 128. I will stick to 128 for now to avoid OOM on 4GB VRAM
# mentioned in previous convo (though not explicitly here).
# Actually, let's stick to 128 to be safe with memory.
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # Standard ImageNet normalization
])

print("Loading dataset...")
data = datasets.ImageFolder("dataset/train", transform=transform)
train_size = int(0.8 * len(data))
val_size = len(data) - train_size
train_data, val_data = torch.utils.data.random_split(
    data, [train_size, val_size], generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_data, batch_size=16)

print(f"Dataset loaded. Train: {train_size}, Val: {val_size}")

# Initialize ResNet18
print("Initializing ResNet18...")
model = models.resnet18(weights='IMAGENET1K_V1')

# Freeze backbone parameters
for param in model.parameters():
    param.requires_grad = False

# Replace the final fully connected layer
# ResNet18 fc in_features is 512
num_ftrs = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_ftrs, 1),
    nn.Sigmoid()
)

model = model.to(device)

criterion = nn.BCELoss()
# Only optimize parameters of the final layer (and any other unfrozen ones, which are none here)
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

best_val_acc = 0.0
best_model_wts = copy.deepcopy(model.state_dict())

start_time = time.time()

num_epochs = 30 
print(f"Starting training for {num_epochs} epochs...")

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        preds = (outputs > 0.5).float()
        running_corrects += torch.sum(preds == labels.data)
        total_samples += imgs.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects.double() / total_samples

    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc.item())

    # Validation phase
    model.eval()
    val_running_loss = 0.0
    val_running_corrects = 0
    val_total_samples = 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            val_running_loss += loss.item() * imgs.size(0)
            preds = (outputs > 0.5).float()
            val_running_corrects += torch.sum(preds == labels.data)
            val_total_samples += imgs.size(0)

    val_epoch_loss = val_running_loss / val_total_samples
    val_epoch_acc = val_running_corrects.double() / val_total_samples

    val_losses.append(val_epoch_loss)
    val_accuracies.append(val_epoch_acc.item())

    print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} - Val Loss: {val_epoch_loss:.4f} Acc: {val_epoch_acc:.4f}")

    if val_epoch_acc > best_val_acc:
        best_val_acc = val_epoch_acc
        best_model_wts = copy.deepcopy(model.state_dict())
        torch.save(model.state_dict(), "best_model.pth")
        print(f"  New best model saved with accuracy: {best_val_acc:.4f}")

time_elapsed = time.time() - start_time
print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
print(f'Best val Acc: {best_val_acc:4f}')

# Load best model weights
model.load_state_dict(best_model_wts)
torch.save(model.state_dict(), "parthDeepfakeV1.pth")


# Plotting
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.legend()
plt.title('Loss')

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Train Acc')
plt.plot(val_accuracies, label='Val Acc')
plt.legend()
plt.title('Accuracy')

plt.savefig('training_plot.png')
print("Training plot saved as training_plot.png")
