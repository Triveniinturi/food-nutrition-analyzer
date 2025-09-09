import torch
from torchvision import transforms
from PIL import Image
import timm

def load_model():
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=101)
    model.load_state_dict(torch.load("models/efficientnet_b0.pth", map_location="cpu"))
    model.eval()
    return model

def predict(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0)

    model = load_model()
    with torch.no_grad():
        outputs = model(x)
        _, pred = outputs.max(1)

    return int(pred.item())

if __name__ == "__main__":
    label = predict("examples/pizza.jpg")
    print(f"Predicted class index: {label}")
