import os
from argparse import ArgumentParser

from ImageTransformer import ImageTransformer
from matplotlib import pyplot as plt


def parse_args():
    parser = ArgumentParser(
        prog="Transformation",
        description="Transformation d'images avec PlantCV.",
    )

    parser.add_argument(
        "--src",
        type=str,
        help="Chemin vers l'image d'entrée ou le dossier d'images.",
    )

    parser.add_argument(
        "--dst",
        type=str,
        required=False,
        help="Chemin de sortie pour les images transformées.",
    )

    parser.add_argument(
        "--mask",
        action="store_true",
        help="Génère un masque HSV avec fond blanc.",
    )

    parser.add_argument(
        "--gaussian-blur",
        action="store_true",
        help="Applique un flou gaussien sur l'image.",
    )

    parser.add_argument(
        "--color-histogram",
        action="store_true",
        help="Génère les histogrammes de couleurs RGB, HSV et LAB.",
    )

    parser.add_argument(
        "--analyze-object",
        action="store_true",
        help="Analyse quantitative de la forme et taille des objets.",
    )

    parser.add_argument(
        "--roi-objects",
        action="store_true",
        help="Analyse visuelle des objets avec contours et propriétés.",
    )

    parser.add_argument(
        "--pseudolandmarks",
        action="store_true",
        help="Génère des points de repère anatomiques sur l'axe vertical.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    transform_processor = ImageTransformer()

    try:
        files = []

        if os.path.isdir(args.src):
            files = [
                os.path.join(args.src, f)
                for f in os.listdir(args.src)
                if f.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                )
            ]
        elif os.path.isfile(args.src):
            if args.src.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                files = [args.src]
            else:
                raise ValueError(f"'{args.src}' n'est pas un fichier "
                                 "image valide.")
        else:
            raise FileNotFoundError

        # Déterminer le mode de traitement selon le type d'argument source
        if os.path.isfile(args.src):
            # Image unique → TOUJOURS affichage
            transform_processor.transform_single_image(files[0], args)
            plt.show()  # Maintenir les plots ouverts
        elif os.path.isdir(args.src):
            # Dossier d'images → TOUJOURS sauvegarde (--dst obligatoire)
            if not args.dst:
                raise ValueError("Le paramètre --dst est obligatoire pour "
                                 "traiter un dossier d'images.")

            # Créer le dossier de destination s'il n'existe pas
            os.makedirs(args.dst, exist_ok=True)

            for file in files:
                transform_processor.save_transformations(file, args.dst, args)

    except FileNotFoundError:
        print(f"Erreur: Fichier '{args.src}' introuvable.")
    except ValueError as ve:
        print(f"Erreur de valeur: {ve}")
    except PermissionError:
        print(f"Erreur: Permission refusée pour '{args.src}'.")
    except Exception as ex:
        print(f"Erreur inattendue : {ex}")


if __name__ == "__main__":
    main()
