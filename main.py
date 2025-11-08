import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn as nn
from PIL import Image
import gradio as gr
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates


templates = Jinja2Templates(directory="templates")

class TinyVGG(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units * 16 * 16,
                      out_features=output_shape)
        )

    def forward(self, x: torch.Tensor):
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        x = self.classifier(x)
        return x


model_0 = TinyVGG(input_shape=3, hidden_units=10, output_shape=2)
model_0.load_state_dict(torch.load("D:/project/final/Marine_plastic_detection_Model/model_0.pth", map_location=torch.device('cpu')))
model_0.eval()

labels = ["Plastic", "No-plastic"]


def predict(testing_img: Image.Image):
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = preprocess(testing_img)
    input_batch = input_tensor.unsqueeze(0)

    with torch.inference_mode():
        pred = model_0(input_batch)

    pred = torch.softmax(pred, dim=1)
    pred_lbl = torch.argmax(pred, dim=1).item()

    return labels[pred_lbl]


app = FastAPI()

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})
    
@app.post("/start")
async def button():
    return RedirectResponse(url="/grad", status_code=303)

@app.get("/grad")
async def grad():
    try:
        interface = gr.Interface(
            fn=predict,
            inputs=[gr.Image(type="pil", label="Upload Image")],
            outputs=[gr.Textbox(label="Prediction")],
            title="Marine Plastic Detection",
            description="Upload an image to classify as Plastic or No-Plastic."
        )
        interface.launch(share=False, inbrowser=True)
        return {"message": "Gradio Interface Launched!"}
    except Exception as e:
        return f"Upload Image Error {e}"

