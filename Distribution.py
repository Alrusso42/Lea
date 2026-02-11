import os
import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict, Counter


def analyze_images(image_folder):
    """
    Analyse récursivement un dossier d'images et groupe par type de fruit.

    Cette fonction:
    1. Parcourt tous les sous-dossiers du dossier principal
    2. Extrait le type de fruit et la condition depuis le nom du dossier
    3. Compte le nombre d'images dans chaque sous-dossier
    4. Retourne une structure de données organisée par fruit

    Args:
        image_folder (str): Chemin vers le dossier contenant les
                           sous-dossiers d'images

    Returns:
        defaultdict(Counter): Structure {fruit_type: {condition: count}}
                             Exemple: {'Apple': {'healthy': 150, 'scab': 120}}
    """

    fruit_data = defaultdict(Counter)

    try:

        for folder_name in os.listdir(image_folder):

            folder_path = os.path.join(image_folder, folder_name)

            if os.path.isdir(folder_path):

                image_count = len([
                    f for f in os.listdir(folder_path)
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
                ])

                # En partant du postulat que les dossiers sont toujours
                # nommés sous la forme "Fruit_Condition" comme dans le dossier
                # fourni dans le sujet
                if image_count > 0:
                    parts = folder_name.split('_', 1)
                    fruit_type = parts[0]
                    condition = (parts[1] if len(parts) > 1
                                 else 'default')

                    fruit_data[fruit_type][condition] = image_count
                else:
                    print(f"Dossier '{folder_name}' vide (aucune image)")

    except PermissionError as e:
        print(f"Erreur de permission: {e}")
    except Exception as e:
        print(f"Erreur lors de l'analyse: {e}")

    return fruit_data


def plot_fruit_charts(fruit_type, conditions_data):
    """
    Génère un graphique combiné (diagramme circulaire + graphique en
    barres) pour un fruit.

    Cette fonction crée une fenêtre avec deux graphiques côte à côte:
    - Gauche: Diagramme circulaire (pie chart) montrant les pourcentages
    - Droite: Graphique en barres montrant les quantités absolues

    Args:
        fruit_type (str): Nom du fruit (ex: "Apple", "Grape")
        conditions_data (Counter): Dictionnaire {condition: count}
                                  Exemple: {"healthy": 150, "scab": 120}
    """

    conditions = list(conditions_data.keys())

    counts = list(conditions_data.values())

    total = sum(counts)

    colors = plt.cm.Set3(np.linspace(0, 1, len(conditions)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    fig.canvas.manager.set_window_title(f'Distribution - {fruit_type}')

    ax1.pie(counts, labels=conditions, autopct='%1.1f%%',
            colors=colors, startangle=90)
    ax1.set_title(f'{fruit_type}\n({total} images)')

    bars = ax2.bar(conditions, counts, color=colors)
    ax2.set_title(f'{fruit_type} - Distribution')
    ax2.set_xlabel('Condition')
    ax2.set_ylabel('Nombre d\'images')

    ax2.tick_params(axis='x', rotation=45)

    for bar, count in zip(bars, counts):
        height = bar.get_height()

        x_position = bar.get_x() + bar.get_width()/2.

        y_position = height + max(counts)*0.01

        ax2.text(x_position, y_position, f'{count}',
                 ha='center',
                 va='bottom',
                 fontweight='bold')

    fig.suptitle(f'Distribution - {fruit_type}', fontsize=16,
                 fontweight='bold')

    plt.tight_layout()

    plt.show()


def generate_augmentation_json(image_folder, fruit_data,
                               output_file="balance.json"):
    """
    Génère un fichier JSON contenant le plan d'augmentation pour
    équilibrer le dataset.

    Cette fonction:
    1. Calcule le nombre maximum d'images parmi toutes les catégories
    2. Arrondit ce maximum à la centaine supérieure
    3. Détermine combien d'augmentations sont nécessaires par catégorie
    4. Sauvegarde toutes ces informations dans un fichier JSON

    Args:
        image_folder (str): Chemin vers le dossier d'images analysé
        fruit_data (defaultdict): Structure de données retournée par
                                  analyze_images()
        output_file (str): Nom du fichier JSON de sortie
    """
    # Collecter toutes les catégories et leurs comptages
    all_categories = {}
    for fruit_type, conditions in fruit_data.items():
        for condition, count in conditions.items():
            category_name = f"{fruit_type}_{condition}"
            all_categories[category_name] = count

    # Calculer le maximum et l'arrondi à la centaine supérieure
    if not all_categories:
        print("Aucune catégorie trouvée pour générer le JSON.")
        return

    original_max = max(all_categories.values())
    # Arrondi à la centaine supérieure: (1646 // 100 + 1) * 100 = 1700
    rounded_target = ((original_max // 100) + 1) * 100

    # Construire la structure JSON épurée
    json_data = {
        "rounded_target_count": rounded_target,
        "categories": {}
    }

    # Remplir les détails par catégorie (seulement augmentations_needed)
    for category_name, current_count in all_categories.items():
        augmentations_needed = max(0, rounded_target - current_count)
        json_data["categories"][category_name] = {
            "augmentations_needed": augmentations_needed
        }

    # Sauvegarder le fichier JSON
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Erreur lors de la création du fichier JSON: {e}")


def main(image_folder):
    """
    Fonction principale qui orchestre tout le processus d'analyse.

    Workflow complet:
    1. Validation du dossier d'entrée
    2. Analyse et comptage des images
    3. Génération des graphiques pour chaque fruit trouvé

    Args:
        image_folder (str): Chemin vers le dossier contenant les
                           sous-dossiers d'images
    """
    # Vérification de l'existence du dossier
    if not os.path.exists(image_folder):
        print(f"Erreur: Le chemin '{image_folder}' n'existe pas.")
        return

    # Vérification que c'est un dossier
    if not os.path.isdir(image_folder):
        print(f"Erreur: '{image_folder}' n'est pas un dossier.")
        return

    try:
        fruit_data = analyze_images(image_folder)

        if not fruit_data:
            print("Aucune image trouvée dans les sous-dossiers.")
            return

        # Générer les graphiques pour chaque fruit
        for fruit_type, conditions_data in fruit_data.items():
            plot_fruit_charts(fruit_type, conditions_data)

        # Générer le fichier JSON pour l'augmentation
        generate_augmentation_json(image_folder, fruit_data)
    except PermissionError:
        print(f"Erreur: Pas de permission pour accéder à '{image_folder}'.")
    except Exception as e:
        print(f"Erreur inattendue: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyse la distribution d'images par fruit",
        epilog="Exemple: python Distribution.py images"
    )

    parser.add_argument(
        'folder',
        help='Dossier contenant les sous-dossiers d\'images organisés par '
             'fruit')

    args = parser.parse_args()
    main(args.folder)
