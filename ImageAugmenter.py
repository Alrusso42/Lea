import torch
import matplotlib.pyplot as plt
from torchvision import io
from torchvision.transforms import v2
from pathlib import Path


class ImageAugmenter:
    """Augmenteur d'images avec 6 techniques de transformation."""

    def __init__(self, image_path, output_dir=None, display_mode=False):
        """
        Initialise l'augmenteur avec le chemin de l'image.

        Args:
            image_path (str): Chemin vers l'image à augmenter
            output_dir (str): Dossier de sortie (None = même dossier que
                             l'original)
            display_mode (bool): Mode affichage (True) ou sauvegarde (False)
        """
        self.image_path = Path(image_path)
        self.image = None
        self.base_name = self.image_path.stem
        self.extension = self.image_path.suffix
        self.output_dir = (Path(output_dir) if output_dir
                           else self.image_path.parent)
        self.display_mode = display_mode
        self.augmented_images = {}

    def load_image(self):
        """Charge l'image."""
        try:
            self.image = io.read_image(str(self.image_path))
            return True
        except Exception as e:
            print(f"Erreur lors du chargement de l'image: {e}")
            return False

    def save_augmented_image(self, transformed_image, suffix):
        """
        Sauvegarde une image transformée ou la stocke pour affichage.

        Args:
            transformed_image: Image PyTorch transformée
            suffix (str): Suffixe pour le nom de fichier
        """
        if self.display_mode:
            # Stocker pour affichage
            self.augmented_images[suffix] = transformed_image
        else:
            # Sauvegarder sur disque
            self.output_dir.mkdir(parents=True, exist_ok=True)
            output_path = (self.output_dir /
                           f"{self.base_name}_{suffix}{self.extension}")
            try:
                io.write_jpeg(transformed_image, str(output_path))
            except Exception as e:
                print(f"Erreur sauvegarde {suffix}: {e}")

    def apply_horizontal_flip(self):
        """Applique un retournement horizontal."""
        transform = v2.Compose([
            v2.ToDtype(torch.uint8),
            v2.RandomHorizontalFlip(p=1.0)
        ])
        result = transform(self.image)
        self.save_augmented_image(result, "Flip")

    def apply_rotation(self):
        """Applique une rotation aléatoire."""
        transform = v2.Compose([
            v2.ToDtype(torch.uint8),
            v2.RandomRotation(degrees=(5, 120))
        ])
        result = transform(self.image)
        self.save_augmented_image(result, "Rotate")

    def apply_perspective_transform(self):
        """Applique une transformation de perspective."""
        transform = v2.Compose([
            v2.ToDtype(torch.uint8),
            v2.RandomPerspective(distortion_scale=0.5, p=1.0)
        ])
        result = transform(self.image)
        self.save_augmented_image(result, "Perspective")

    def apply_brightness_adjustment(self):
        """Ajuste la luminosité de l'image."""
        transform = v2.Compose([
            v2.ToDtype(torch.uint8),
            v2.ColorJitter(brightness=(0.4, 1.6))
        ])
        result = transform(self.image)
        self.save_augmented_image(result, "Brightness")

    def apply_contrast_adjustment(self):
        """Ajuste le contraste de l'image."""
        transform = v2.Compose([
            v2.ToDtype(torch.uint8),
            v2.ColorJitter(contrast=(0.5, 3.0))
        ])
        result = transform(self.image)
        self.save_augmented_image(result, "Contrast")

    def apply_saturation_adjustment(self):
        """Ajuste la saturation de l'image."""
        transform = v2.Compose([
            v2.ToDtype(torch.uint8),
            v2.ColorJitter(saturation=(0.5, 3.0))
        ])
        result = transform(self.image)
        self.save_augmented_image(result, "Saturation")

    def generate_specific_augmentation(self, technique_name):
        """
        Génère une augmentation spécifique selon la technique demandée.

        Args:
            technique_name (str): Nom de la technique ('Flip', 'Rotate', etc.)

        Returns:
            bool: True si succès, False sinon
        """
        if not self.load_image():
            return False

        try:
            if technique_name == 'Flip':
                self.apply_horizontal_flip()
            elif technique_name == 'Rotate':
                self.apply_rotation()
            elif technique_name == 'Perspective':
                self.apply_perspective_transform()
            elif technique_name == 'Brightness':
                self.apply_brightness_adjustment()
            elif technique_name == 'Contrast':
                self.apply_contrast_adjustment()
            elif technique_name == 'Saturation':
                self.apply_saturation_adjustment()
            else:
                print(f"Technique inconnue: {technique_name}")
                return False
            return True
        except Exception as e:
            print(f"Erreur lors de l'augmentation {technique_name}: {e}")
            return False

    def generate_all_augmentations(self):
        """Génère toutes les 6 augmentations de l'image."""
        if not self.load_image():
            return False

        try:
            self.apply_horizontal_flip()
            self.apply_rotation()
            self.apply_perspective_transform()
            self.apply_brightness_adjustment()
            self.apply_contrast_adjustment()
            self.apply_saturation_adjustment()

            # Si mode affichage, créer le plot
            if self.display_mode:
                self.display_augmentations()

            return True
        except Exception as e:
            print(f"Erreur lors de l'augmentation: {e}")
            return False

    def display_augmentations(self):
        """Affiche l'image originale et les 6 augmentations dans un plot."""
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle(f'Augmentations - {self.base_name}', fontsize=16,
                     fontweight='bold')

        # Image originale
        original_img = self.image.permute(1, 2, 0).numpy()
        axes[0, 0].imshow(original_img)
        axes[0, 0].set_title('Original')
        axes[0, 0].axis('off')

        # Images augmentées
        augmentation_names = ['Flip', 'Rotate', 'Perspective', 'Brightness',
                              'Contrast', 'Saturation']
        positions = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)]

        for name, (row, col) in zip(augmentation_names, positions):
            if name in self.augmented_images:
                aug_img = self.augmented_images[name].permute(1, 2, 0).numpy()
                axes[row, col].imshow(aug_img)
                axes[row, col].set_title(name)
                axes[row, col].axis('off')

        # Masquer la dernière cellule
        axes[1, 3].axis('off')

        plt.tight_layout()
        plt.show()
