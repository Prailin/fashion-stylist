import torch
import torchvision.transforms as transforms
from PIL import Image
from torchvision import models

class FashionEmbedder:
    def __init__(self):
        self.model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def encode_image(self, image_path):
        img = Image.open(image_path).convert("RGB")
        img = self.transform(img).unsqueeze(0)

        with torch.no_grad():
            features = self.model(img)

        return features
