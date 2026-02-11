import torch
import torch.nn as nn
import sys
import argparse
import matplotlib.pyplot as plt
import os
import glob
import cv2
import numpy as np

from PIL import Image
from torchvision import transforms
from ImageTransformer import ImageTransformer


# Définition du modèle (même que train.py)
class LeafClassifier(nn.Module):
    def __init__(self, NUM_CLASSES):
        super(LeafClassifier, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.conv3 = nn.Conv2d(64, 128, 3, 1)
        self.conv4 = nn.Conv2d(128, 256, 3, 1)
        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(256 * 6 * 6, 512)  # Pour 128x128
        self.fc2 = nn.Linear(512, NUM_CLASSES)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.relu(self.conv3(x))
        x = self.pool(x)
        x = torch.relu(self.conv4(x))
        x = self.pool(x)

        x = x.view(-1, 256 * 6 * 6)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def plot_result(img: Image, predicted: str) -> None:
    # Créer le masque et l'image sous masque
    transformer = ImageTransformer()

    # Convertir PIL en format OpenCV (BGR)
    img_array = np.array(img)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    # Créer le masque HSV
    mask = transformer.create_hsv_mask(img_bgr)

    # Appliquer le masque
    masked_img = transformer.apply_mask(img_bgr, mask)

    # Convertir de BGR vers RGB pour matplotlib
    masked_img_rgb = cv2.cvtColor(masked_img, cv2.COLOR_BGR2RGB)

    # Créer un subplot avec fond noir
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.patch.set_facecolor('black')

    # Image originale
    axes[0].imshow(img)
    axes[0].axis('off')
    axes[0].set_title('Image Originale', fontsize=14, fontweight='bold',
                      color='white')

    # Image sous masque
    axes[1].imshow(masked_img_rgb)
    axes[1].axis('off')
    axes[1].set_title('Image sous Masque HSV', fontsize=14,
                      fontweight='bold', color='white')

    # Titre principal
    fig.suptitle(f'Predicted Disease: {predicted}', fontsize=16,
                 fontweight='bold', color='white')

    # Ajouter le texte de la classe prédite en bas
    fig.text(0.5, 0.02, f'Class predicted: {predicted}',
             ha='center', fontsize=18, fontweight='bold', color='cyan')

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.1)  # Laisser de la place pour le texte
    plt.show()


def predict(file_path: str) -> None:
    original_image = Image.open(file_path)
    test_image = transform(original_image)
    test_image = test_image.unsqueeze(0)

    with torch.no_grad():
        output = model(test_image)
        _, predicted = torch.max(output, 1)

    predicted_label = idx2class[predicted.item()]
    plot_result(original_image, predicted_label)
    print(f"Prediction: {predicted_label}")


def main(file_path: str) -> None:
    try:
        if (file_path):
            predict(sys.argv[1])
        else:
            print(f"Usage: {sys.argv[0]} [path_to_image]")
    except Exception as e:
        print(e)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="A program to predict a type of disease of leaf."
    )

    parser.add_argument(
        "file_path",
        type=str,
        nargs="?",
        help="Image file path."
    )

    args = parser.parse_args()

    # Définition des classes (même ordre qu'ImageFolder)
    class_to_idx = {
        'Apple_Black_rot': 0, 'Apple_healthy': 1, 'Apple_rust': 2,
        'Apple_scab': 3, 'Grape_Black_rot': 4, 'Grape_Esca': 5,
        'Grape_healthy': 6, 'Grape_spot': 7
    }
    idx2class = {v: k for k, v in class_to_idx.items()}

    model = LeafClassifier(NUM_CLASSES=8)

    # Charger le modèle sauvegardé par train.py
    model_path = "leaffliction_best.pth"
    if os.path.exists(model_path):
        print(f"Loading model: {model_path}")
        try:
            model.load_state_dict(torch.load(model_path,
                                             weights_only=True))
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            sys.exit(1)
    else:
        print("❌ No trained model found! Please run 'python train.py "
              "images' first.")
        sys.exit(1)

    model.eval()

    # Transformations (même que train.py - 128x128)
    transform = transforms.Compose([
        transforms.Resize((128, 128)),  # Même que train.py
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    main(args.file_path)
