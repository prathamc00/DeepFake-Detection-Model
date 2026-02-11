import torch
from torchvision import transforms
from PIL import Image
import torchvision.models as models
import torch.nn as nn
import sys

# Define transformations (MUST match training/eval)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def load_model(model_path="parthDeepfakeV1.pth"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Initialize ResNet18
    model = models.resnet18(weights=None)
    
    # Modify final layer
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5), # Match training architecture
        nn.Linear(num_ftrs, 1),
        nn.Sigmoid()
    )
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

    model.to(device)
    model.eval()
    return model

def predict_image(image_path, model):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        image = Image.open(image_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device) # Add batch dimension
        
        with torch.no_grad():
            output = model(image)
            prediction = output.item()
            
        return prediction
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
    else:
        model = load_model()
        if model:
            image_path = sys.argv[1]
            score = predict_image(image_path, model)
            if score is not None:
                label = "FAKE" if score > 0.5 else "REAL"
                print(f"Prediction: {label} (Score: {score:.4f})")
                
                # Optional: Confidence score
                confidence = score if score > 0.5 else 1 - score
                print(f"Confidence: {confidence*100:.2f}%")
