from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import os
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HF_TOKEN = os.environ.get("HF_TOKEN", "")
SYSTEM = "You are CellScan AI Assistant for a malaria detection project. ResNet18 model, NIH dataset 27558 images, 96.78% accuracy, PyTorch. Answer under 80 words."

# Built-in knowledge base for when HF_TOKEN is not available
KNOWLEDGE_BASE = {
    "accuracy": "The CellScan AI model achieves a test accuracy of approximately 96.78% on the NIH Malaria Cell Images dataset. This high accuracy demonstrates the effectiveness of transfer learning with ResNet18 for medical image classification tasks.",
    "model": "CellScan AI uses a ResNet18 architecture with transfer learning from ImageNet pretrained weights. The final fully connected layer is modified for binary classification (Parasitized vs Uninfected). The model is trained using PyTorch with CrossEntropyLoss and Adam optimizer.",
    "dataset": "The model is trained on the NIH Malaria Cell Images dataset containing 27,558 cell images — 13,779 Parasitized and 13,779 Uninfected samples. The dataset is split into 80% training and 20% testing sets with data augmentation applied during training.",
    "architecture": "ResNet18 (Residual Network with 18 layers) is used as the backbone. It features skip connections that help prevent the vanishing gradient problem. The pretrained ImageNet weights provide excellent feature extraction capabilities for cell image analysis.",
    "training": "The model is trained for 5 epochs using the Adam optimizer with a learning rate of 0.001. Training includes data augmentation (random horizontal flip, rotation, color jitter) and uses CrossEntropyLoss. Images are resized to 224x224 pixels.",
    "gradcam": "Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize which regions of the cell images the model focuses on for its predictions. This provides interpretability and helps verify the model is looking at relevant biological features.",
    "limitation": "Key limitations include: trained only on the NIH dataset which may not generalize to all microscopy setups, binary classification only (no severity grading), requires quality cell images, and performance may vary with different staining techniques or imaging equipment.",
    "malaria": "Malaria is a life-threatening disease caused by Plasmodium parasites transmitted through infected Anopheles mosquitoes. CellScan AI helps detect parasitized red blood cells in thin blood smear images, potentially enabling faster and more accessible diagnosis in resource-limited settings.",
    "default": "CellScan AI is a malaria detection system using a ResNet18 deep learning model trained on the NIH dataset with 27,558 cell images. It achieves ~96.78% accuracy in classifying cells as Parasitized or Uninfected. The model uses transfer learning from ImageNet and includes Grad-CAM visualization for interpretability."
}

def get_local_response(message: str) -> str:
    """Generate a response from the built-in knowledge base."""
    msg_lower = message.lower()

    if any(w in msg_lower for w in ["accuracy", "accurate", "performance", "score", "percent"]):
        return KNOWLEDGE_BASE["accuracy"]
    elif any(w in msg_lower for w in ["model", "resnet", "network", "cnn"]):
        return KNOWLEDGE_BASE["model"]
    elif any(w in msg_lower for w in ["dataset", "data", "image", "sample", "nih"]):
        return KNOWLEDGE_BASE["dataset"]
    elif any(w in msg_lower for w in ["architecture", "layer", "structure", "backbone"]):
        return KNOWLEDGE_BASE["architecture"]
    elif any(w in msg_lower for w in ["train", "epoch", "optimizer", "learn", "augment"]):
        return KNOWLEDGE_BASE["training"]
    elif any(w in msg_lower for w in ["grad-cam", "gradcam", "cam", "visualiz", "interpret", "explain"]):
        return KNOWLEDGE_BASE["gradcam"]
    elif any(w in msg_lower for w in ["limit", "weakness", "drawback", "issue", "problem"]):
        return KNOWLEDGE_BASE["limitation"]
    elif any(w in msg_lower for w in ["malaria", "parasite", "disease", "mosquito", "blood"]):
        return KNOWLEDGE_BASE["malaria"]
    else:
        return KNOWLEDGE_BASE["default"]


class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def chat(req: ChatRequest):
    # If no HF_TOKEN, use local knowledge base
    if not HF_TOKEN or len(HF_TOKEN.strip()) < 10:
        reply = get_local_response(req.message)
        return {"reply": reply}

    # Otherwise use HuggingFace API
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            res = await client.post(
                "https://router.huggingface.co/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {HF_TOKEN}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "meta-llama/Llama-3.1-8B-Instruct",
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": req.message}
                    ],
                    "max_tokens": 120,
                    "temperature": 0.7
                }
            )

            data = res.json()

            try:
                reply = data["choices"][0]["message"]["content"]
                return {"reply": reply}
            except (KeyError, IndexError):
                # If HF API returns an error, fall back to local
                reply = get_local_response(req.message)
                return {"reply": reply}
    except Exception:
        # On any error, fall back to local knowledge base
        reply = get_local_response(req.message)
        return {"reply": reply}
