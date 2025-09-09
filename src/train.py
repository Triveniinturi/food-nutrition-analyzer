import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import timm, os

def main():
    data_dir = "data/food101"
    batch_size = 32
    epochs = 1  # for quick test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    train_dataset = datasets.Food101(root=data_dir, split="train", transform=transform, download=True)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=101)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    model.train()
    for epoch in range(epochs):
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            if i % 100 == 0:
                print(f"Epoch {epoch+1}, Step {i}, Loss: {loss.item():.4f}")

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/efficientnet_b0.pth")
    print("✅ Model saved to models/efficientnet_b0.pth")

if __name__ == "__main__":
    main()
