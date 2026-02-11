import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
import torchvision.models as models
from PIL import Image
import time

# --- Page Config ---
st.set_page_config(
    page_title="DeepFake Detector",
    page_icon="🕵️",
    layout="centered"
)

# --- Styling ---
st.markdown("""
    <style>
    .title {
        text-align: center;
        color: #FF4B4B;
    }
    .stAlert {
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Model Loading ---
@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        # Initialize ResNet18
        model = models.resnet18(weights=None)
        
        # Modify final layer (Must match training architecture)
        num_ftrs = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5), 
            nn.Linear(num_ftrs, 1),
            nn.Sigmoid()
        )
        
        # Load weights
        model.load_state_dict(torch.load("parthDeepfakeV1.pth", map_location=device))
        model.eval()
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

model, device = load_model()

# --- Transformations ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- UI ---
st.markdown("<h1 class='title'>🕵️ DeepFake Detection System</h1>", unsafe_allow_html=True)
st.write("Upload an image to detect if it is **REAL** or **FAKE**.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display Image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    if st.button('Analyze Image'):
        if model:
            with st.spinner('Analyzing...'):
                # Preprocess
                img_t = transform(image).unsqueeze(0)
                if device == "cuda":
                    model.to(device)
                    img_t = img_t.to(device)

                # Predict
                with torch.no_grad():
                    start_time = time.time()
                    output = model(img_t)
                    score = output.item()
                    end_time = time.time()

                # Display Results
                label = "FAKE" if score > 0.5 else "REAL"
                confidence = score if score > 0.5 else 1 - score
                
                st.write(f"Inference Time: {end_time - start_time:.4f}s")
                
                if label == "FAKE":
                    st.error(f"🚨 **Result: FAKE** (Confidence: {confidence:.2%})")
                else:
                    st.success(f"✅ **Result: REAL** (Confidence: {confidence:.2%})")
                    
                st.progress(score)
                st.caption("Score close to 0 is Real, close to 1 is Fake")

# --- Sidebar ---
st.sidebar.header("About")
st.sidebar.info("This model uses a **ResNet18** architecture trained on DeepFake datasets. It analyzes visual artifacts to determine authenticity.")
st.sidebar.write("Developed by **Prath**")
