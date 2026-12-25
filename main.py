from fastapi import FastAPI, File, UploadFile, HTTPException
import io
import uvicorn
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms


class Imagewoof(nn.Module):
    def __init__(self):
        super(Imagewoof, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Imagewoof().to(device)
woof_app = FastAPI()
model.load_state_dict(torch.load("Imagewoof.pth", map_location=device))
model.to(device)
model.eval()


transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

class_names = ['Australian_terrier', 'Border_terrier', 'English_foxhound', 'Old_English_sheepdog', 'Rhodesian_ridgeback',
               'Samoyed', 'Shih-Tzu', 'beagle', 'dingo', 'golden_retriever']

@woof_app.post("/predict")
async def predict_archive(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(
                status_code=400,
                detail="No image uploaded"
            )

        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        image_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(image_tensor)
            class_id = pred.argmax(dim=1).item()

        return {
            "class_id": class_id,
            "class_name": class_names[class_id]
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


if __name__ == "__main__":
    uvicorn.run(woof_app, host="127.0.0.1", port=8000)


