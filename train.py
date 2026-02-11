import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import subprocess
import zipfile
import sys
import os

# Variables globales pour tracking des losses et précision
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

# Transformations OPTIMISEES (128x128 au lieu de 256x256)
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # CHANGE !
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])


class LeafClassifier(nn.Module):
    def __init__(self, NUM_CLASSES):
        super(LeafClassifier, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.conv3 = nn.Conv2d(64, 128, 3, 1)
        self.conv4 = nn.Conv2d(128, 256, 3, 1)
        self.pool = nn.MaxPool2d(2, 2)

        # Adapte pour 128x128
        self.fc1 = nn.Linear(256 * 6 * 6, 512)  # CHANGE !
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

        x = x.view(-1, 256 * 6 * 6)  # CHANGE !
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# Train avec moins de prints
def train_one_epoch(epoch_index: int) -> tuple:
    running_loss = 0.0
    correct = 0
    total = 0

    for i, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs, labels

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        # Calculer précision
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # Print tous les 10 lots seulement
        if i % 10 == 0:
            print(f"\tBatch [{i + 1}/{len(train_loader)}] - "
                  f"Loss {loss.item():.4f}")

    avg_loss = running_loss / len(train_loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def train() -> None:
    epoch_number = 0
    best_vloss = 1_000_000.
    print("\nDébut de l'entraînement - {} époques".format(epochs))

    for epoch in range(epochs):
        print("\nÉpoque [{}/{}]".format(epoch + 1, epochs))

        model.train(True)
        avg_loss, train_acc = train_one_epoch(epoch_number)

        # Validation
        model.eval()
        running_vloss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for i, (vinputs, vlabels) in enumerate(val_loader):
                vinputs, vlabels = vinputs, vlabels
                voutputs = model(vinputs)
                vloss = criterion(voutputs, vlabels)
                running_vloss += vloss

                # Calculer précision validation
                _, predicted = torch.max(voutputs.data, 1)
                total += vlabels.size(0)
                correct += (predicted == vlabels).sum().item()

        avg_vloss = running_vloss / (i + 1)
        val_acc = 100 * correct / total
        print(f"Loss training {avg_loss:.4f} validation {avg_vloss:.4f}")

        # Stocker les losses et précisions pour le plot
        train_losses.append(avg_loss)
        val_losses.append(avg_vloss.item())
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            model_path = "leaffliction_best.pth"
            torch.save(model.state_dict(), model_path)

        epoch_number += 1

    print("\nEntraînement terminé!")

    # Afficher le plot des courbes d'apprentissage
    plot_training_curves()

    # Créer le fichier .zip avec modèle + images augmentées
    create_results_zip()


def create_results_zip():
    """Créer un fichier .zip contenant le modèle et les images augmentées."""
    zip_name = "directory.zip"
    model_path = "leaffliction_best.pth"
    augmented_folder = "augmented-directory"

    print(f"\nCréation du fichier {zip_name}...")

    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Ajouter le modèle en le copiant (sans le supprimer)
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                zipf.writestr(model_path, f.read())
            print(f"Modèle {model_path} ajouté au ZIP")

        # Ajouter le dossier augmented-directory
        if os.path.exists(augmented_folder):
            for root, dirs, files in os.walk(augmented_folder):
                for file in files:
                    file_path = os.path.join(root, file)
                    arc_path = os.path.relpath(file_path, '.')
                    zipf.write(file_path, arc_path)
            print(f"Dossier {augmented_folder} ajouté au ZIP")
        else:
            print(f"Attention: Le dossier {augmented_folder} n'existe pas!")

    print(f"Fichier {zip_name} créé avec succès!")
    print(f"Modèle {model_path} également disponible dans le répertoire courant")


def plot_training_curves():
    """Affiche un plot statique avec courbes de loss et précision."""
    epochs_range = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Subplot 1: Courbes de Loss
    ax1.plot(epochs_range, train_losses, 'b-', linewidth=2,
             label='Perte Entraînement', marker='o', markersize=4)
    ax1.plot(epochs_range, val_losses, 'r-', linewidth=2,
             label='Perte Validation', marker='s', markersize=4)
    ax1.set_xlabel('Époque', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Perte', fontsize=12, fontweight='bold')
    ax1.set_title('Courbes de Perte', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Subplot 2: Courbes de Précision
    ax2.plot(epochs_range, train_accuracies, 'b-', linewidth=2,
             label='Précision Entraînement', marker='o', markersize=4)
    ax2.plot(epochs_range, val_accuracies, 'r-', linewidth=2,
             label='Précision Validation', marker='s', markersize=4)
    ax2.set_xlabel('Époque', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Précision (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Courbes de Précision', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train.py <dossier_images>")
        sys.exit(1)

    IMAGE_FOLDER = sys.argv[1]

    # Vérifier que c'est un dossier valide
    if not os.path.isdir(IMAGE_FOLDER):
        print(f"Erreur: '{IMAGE_FOLDER}' n'est pas un dossier valide!")
        print("Veuillez fournir un dossier contenant des "
              "sous-dossiers d'images (ex: 'images' ou 'augmented')")
        sys.exit(1)

    # Exécuter automatiquement l'augmentation sur le dataset
    print(f"\nExécution de l'augmentation sur {IMAGE_FOLDER}...")
    try:
        result = subprocess.run(["python", "Augmentation.py", IMAGE_FOLDER],
                                check=True, capture_output=True, text=True)
        print("Augmentation terminée avec succès!")
    except subprocess.CalledProcessError as e:
        print(f"Erreur lors de l'augmentation: {e}")
        sys.exit(1)
    except FileNotFoundError:
        print("Erreur: Augmentation.py introuvable!")
        sys.exit(1)

    # Utiliser le dossier augmenté pour l'entraînement
    AUGMENTED_FOLDER = "augmented-directory"
    if not os.path.isdir(AUGMENTED_FOLDER):
        print("Erreur: Le dossier 'augmented-directory' n'a pas été créé!")
        sys.exit(1)

    # Hyperparameters OPTIMISES
    lr = 0.001  # Un peu plus petit
    batch_size = 64  # CHANGE ! (32 si CPU, 64-128 si GPU)
    epochs = 5  # CHANGE pour tester rapidement

    # Load Dataset depuis le dossier augmenté
    dataset = datasets.ImageFolder(root=AUGMENTED_FOLDER, transform=transform)
    NUM_CLASSES = len(dataset.classes)
    class_to_idx = dataset.class_to_idx

    # Split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    gen = torch.Generator().manual_seed(42)
    train_data, val_data = random_split(dataset, [train_size, val_size],
                                        generator=gen)

    train_loader = DataLoader(train_data, batch_size, shuffle=True,
                              num_workers=2)
    val_loader = DataLoader(val_data, batch_size, shuffle=False,
                            num_workers=2)

    print(f"Lots - entraînement: {len(train_loader)}, "
          f"validation: {len(val_loader)}")
    print(f"Images - entraînement: {len(train_data)}, "
          f"validation: {len(val_data)}")

    # Model
    model = LeafClassifier(NUM_CLASSES)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train()
