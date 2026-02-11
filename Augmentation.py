import os
import argparse
import json
import shutil
import random
from pathlib import Path
from ImageAugmenter import ImageAugmenter


def load_balance_config(balance_file="balance.json"):
    """
    Charge la configuration d'équilibrage depuis le fichier JSON.

    Args:
        balance_file (str): Chemin vers le fichier balance.json

    Returns:
        dict: Configuration ou None si erreur
    """
    try:
        with open(balance_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Erreur: Le fichier '{balance_file}' n'existe pas.")
        print("Veuillez d'abord lancer Distribution.py pour analyser "
              "votre dataset.")
        return None
    except json.JSONDecodeError as e:
        print(f"Erreur: Le fichier '{balance_file}' n'est pas un JSON "
              f"valide: {e}")
        return None
    except Exception as e:
        print(f"Erreur lors de la lecture de '{balance_file}': {e}")
        return None


def copy_original_dataset(source_dir, target_dir):
    """
    Copie le dataset original vers le dossier augmenté.

    Args:
        source_dir (Path): Dossier source (images/)
        target_dir (Path): Dossier cible (augmented/)
    """
    try:
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(source_dir, target_dir)
        print(f"Dataset original copié vers '{target_dir}'")
        return True
    except Exception as e:
        print(f"Erreur lors de la copie: {e}")
        return False


def calculate_augmentation_distribution(num_images, total_augmentations):
    """
    Calcule comment répartir les augmentations sur les images.

    Args:
        num_images (int): Nombre d'images dans la catégorie
        total_augmentations (int): Nombre total d'augmentations nécessaires

    Returns:
        tuple: (augmentations_par_image, images_avec_augmentation_extra)
    """
    if num_images == 0:
        return 0, 0

    base_augmentations = total_augmentations // num_images
    extra_augmentations = total_augmentations % num_images

    return base_augmentations, extra_augmentations


def get_augmentation_techniques(count, start_offset=0):
    """
    Retourne les techniques d'augmentation en rotation cyclique avec décalage.

    Args:
        count (int): Nombre d'augmentations à faire
        start_offset (int): Décalage de départ dans le tableau des techniques

    Returns:
        list: Liste des techniques à appliquer
    """
    techniques = ['Flip', 'Rotate', 'Perspective', 'Brightness',
                  'Contrast', 'Saturation']
    return [techniques[(i + start_offset) % len(techniques)]
            for i in range(count)]


def process_directory(input_dir):
    """
    Traite un dossier d'images en utilisant la configuration d'équilibrage.

    Args:
        input_dir (str): Dossier d'entrée
    """
    input_path = Path(input_dir)
    augmented_path = input_path.parent / "augmented-directory"
    # 1. Charger la configuration d'équilibrage
    balance_config = load_balance_config()
    if not balance_config:
        return
    # 2. Copier le dataset original
    if not copy_original_dataset(input_path, augmented_path):
        return
    # 3. Traiter chaque catégorie avec décalage des techniques
    image_extensions = {'.jpg', '.jpeg', '.png'}
    total_augmentations_created = 0
    category_index = 0  # Compteur pour décaler les techniques par catégorie
    print(f"\nDébut de l'équilibrage (target: "
          f"{balance_config['rounded_target_count']} images/catégorie)")
    for category_name, category_info in balance_config['categories'].items():
        augmentations_needed = category_info['augmentations_needed']
        if augmentations_needed == 0:
            print(f"  {category_name}: Déjà équilibrée - "
                  "aucune augmentation nécessaire")
            continue
        # Trouver le dossier correspondant
        category_path = augmented_path / category_name
        if not category_path.exists():
            print(f"  {category_name}: Dossier introuvable - ignoré")
            continue
        # Lister les images existantes
        existing_images = [f for f in category_path.iterdir()
                           if f.is_file() and
                           f.suffix.lower() in image_extensions]
        if not existing_images:
            print(f"  {category_name}: Aucune image trouvée - ignoré")
            continue
        # Calculer la répartition des augmentations
        base_augs, extra_augs = calculate_augmentation_distribution(
            len(existing_images), augmentations_needed)
        # Déterminer l'offset de techniques pour cette catégorie
        technique_offset = category_index % 6  # 6 techniques disponibles
        techniques_used = ['Flip', 'Rotate', 'Perspective', 'Brightness',
                           'Contrast', 'Saturation']
        start_technique = techniques_used[technique_offset]
        print(f"  {category_name}: {augmentations_needed} augmentations "
              "nécessaires")
        print(f"    Répartition: {base_augs} par image + {extra_augs} "
              "images avec 1 extra")
        print(f"    Techniques à partir de: {start_technique} "
              f"(offset {technique_offset})")
        # Sélectionner aléatoirement les images qui recevront
        # l'augmentation extra
        extra_indices = set(random.sample(
            range(len(existing_images)),
            min(extra_augs, len(existing_images))))
        category_augmentations = 0
        # Traiter chaque image
        for idx, image_file in enumerate(existing_images):
            # Calculer le nombre d'augmentations pour cette image
            augmentations_for_this_image = base_augs
            if idx in extra_indices:  # Images sélectionnées aléatoirement
                # reçoivent l'augmentation extra
                augmentations_for_this_image += 1
            if augmentations_for_this_image == 0:
                continue
            # Générer les augmentations pour cette image avec l'offset
            # de catégorie
            techniques = get_augmentation_techniques(
                augmentations_for_this_image, technique_offset)
            for tech_idx, technique in enumerate(techniques):
                # Créer une nouvelle instance pour chaque augmentation
                # (recharge l'image originale)
                augmenter = ImageAugmenter(
                    image_file, category_path, display_mode=False)
                if augmenter.generate_specific_augmentation(technique):
                    category_augmentations += 1
                    total_augmentations_created += 1
        print(f"    -> {category_augmentations} augmentations créées")
        category_index += 1  # Incrémenter pour la prochaine catégorie
    print(f"\nÉquilibrage terminé: {total_augmentations_created} "
          "augmentations créées au total")
    print(f"Dataset équilibré disponible dans: {augmented_path}")


def path_exists(input_path):
    """Vérifie si le chemin existe."""
    return os.path.exists(input_path)


def is_valid_image_file(file_path):
    """Vérifie si le fichier est une image valide."""
    if not os.path.isfile(file_path):
        return False

    valid_extensions = {'.jpg', '.jpeg', '.png'}
    file_extension = Path(file_path).suffix.lower()
    return file_extension in valid_extensions


def is_directory(input_path):
    """Vérifie si le chemin est un dossier."""
    return os.path.isdir(input_path)


def validate_and_process_input(input_path):
    """
    Valide l'entrée et lance le traitement approprié.

    Args:
        input_path (str): Chemin d'entrée

    Returns:
        int: Code de retour (0 = succès, 1 = erreur)
    """
    # Vérifier l'existence
    if not path_exists(input_path):
        print(f"Erreur: Le chemin '{input_path}' n'existe pas.")
        return 1

    # Mode fichier image
    if is_valid_image_file(input_path):
        augmenter = ImageAugmenter(input_path, display_mode=True)
        if augmenter.generate_all_augmentations():
            return 0
        else:
            print("Échec de l'augmentation.")
            return 1

    # Mode dossier
    elif is_directory(input_path):
        process_directory(input_path)
        return 0

    # Cas d'erreur
    else:
        if os.path.isfile(input_path):
            print("Erreur: Extension de fichier non supportée.")
        else:
            print("Erreur: Type de chemin non reconnu.")
        return 1


def main():
    """Fonction principale du programme."""
    parser = argparse.ArgumentParser(
        description="Augmente des images avec 6 techniques de transformation"
    )
    parser.add_argument(
        'input_path',
        nargs='+',  # Accepte un ou plusieurs arguments
        help='Chemin vers une image (affichage) ou un dossier '
             '(sauvegarde dans augmented/)'
    )

    args = parser.parse_args()

    # Reconstituer le chemin si fragmenté par les espaces
    input_path = (' '.join(args.input_path)
                  if isinstance(args.input_path, list)
                  else args.input_path)

    # Validation et traitement
    return validate_and_process_input(input_path)


if __name__ == "__main__":
    exit(main())
