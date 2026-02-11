import os
import cv2
import numpy as np
from matplotlib import pyplot as plt
from plantcv import plantcv as pcv


class ImageTransformer:
    def __init__(self):
        """Initialise la classe ImageTransformer pour les transformations
        PlantCV"""
        pass

    def create_hsv_mask(self, rgb_img):
        """Crée un masque HSV automatique pour la végétation"""
        hsv_image = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2HSV)
        # Valeurs optimisées pour la végétation (vert)
        lower_bound = np.array([35, 40, 40])
        upper_bound = np.array([85, 255, 255])
        mask = cv2.inRange(hsv_image, lower_bound, upper_bound)
        return mask

    def apply_mask(self, rgb_img, mask):
        """Applique un masque sur l'image"""
        mask_image = pcv.apply_mask(img=rgb_img, mask=mask, mask_color="white")
        return mask_image

    def gaussian_blur(self, mask):
        """Applique un flou gaussien"""
        gaussian_img = pcv.gaussian_blur(img=mask, ksize=(3, 3))
        return gaussian_img

    def roi_analysis(self, rgb_img, mask):
        """Analyse de la région d'intérêt"""
        height, width, _ = rgb_img.shape
        rect_roi = pcv.roi.rectangle(
            img=rgb_img, x=0, y=0, h=height, w=width)
        # Utilisation d'OpenCV pour éviter le warning PlantCV avec fill()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        filtered_mask = pcv.roi.filter(
            mask=cleaned_mask, roi=rect_roi, roi_type="partial")
        shape_img = pcv.analyze.size(img=rgb_img, labeled_mask=filtered_mask)
        return shape_img

    def analyze_object(self, rgb_img, mask):
        """Analyse des objets avec OpenCV (alternative à pcv.find_objects)"""
        # Utiliser OpenCV pour trouver les contours
        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Créer une copie de l'image pour dessiner
        analyze_image = rgb_img.copy()

        # Dessiner les contours et calculer des propriétés
        for contour in contours:
            if cv2.contourArea(contour) > 100:  # Filtrer les petits objets
                # Dessiner le contour en vert
                cv2.drawContours(analyze_image, [contour], -1,
                                 (0, 255, 0), 2)

                # Calculer et dessiner le centre de masse
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.circle(analyze_image, (cx, cy), 5, (255, 0, 0), -1)

                # Calculer et dessiner le rectangle englobant
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(analyze_image, (x, y), (x + w, y + h),
                              (255, 255, 0), 2)

        return analyze_image

    def pseudolandmarks(self, rgb_img, mask):
        """Génère des pseudolandmarks sur l'axe Y avec OpenCV"""
        # Utiliser OpenCV pour trouver les contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        # Créer l'image avec les landmarks
        landmark_img = rgb_img.copy()

        # Pour chaque contour significatif, calculer des landmarks sur l'axe Y
        for contour in contours:
            if cv2.contourArea(contour) > 500:  # Filtrer les petits objets
                # Trouver les points extrêmes sur l'axe Y
                topmost = tuple(contour[contour[:, :, 1].argmin()][0])
                bottommost = tuple(contour[contour[:, :, 1].argmax()][0])

                # Calculer le centre vertical
                center_y = (topmost[1] + bottommost[1]) // 2
                leftmost = tuple(contour[contour[:, :, 0].argmin()][0])
                rightmost = tuple(contour[contour[:, :, 0].argmax()][0])
                center_x = (leftmost[0] + rightmost[0]) // 2
                center_v = (center_x, center_y)

                # Dessiner les landmarks avec des couleurs différentes
                cv2.circle(landmark_img, topmost, 8, (0, 255, 0), -1)  # Vert
                cv2.circle(landmark_img, bottommost, 8, (255, 0, 0),
                           -1)  # Bleu
                cv2.circle(landmark_img, center_v, 8, (0, 0, 255), -1)  # Rouge

        return landmark_img

    def color_histogram(self, rgb_img, mask):
        """Génère l'histogramme des couleurs"""
        total_masked_pixels = cv2.countNonZero(mask)
        if total_masked_pixels == 0:
            return None

        _, rgb_data = pcv.visualize.histogram(img=rgb_img, mask=mask,
                                              hist_data=True)
        hsv_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2HSV)
        _, hsv_data = pcv.visualize.histogram(img=hsv_img, mask=mask,
                                              hist_data=True)
        lab_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2LAB)
        _, lab_data = pcv.visualize.histogram(img=lab_img, mask=mask,
                                              hist_data=True)

        all_data = [
            (rgb_data, ["blue", "green", "red"], "RGB"),
            (hsv_data, ["hue", "saturation", "value"], "HSV"),
            (lab_data, ["L*", "a*", "b*"], "LAB"),
        ]

        fig = plt.figure(figsize=(15, 7))
        colors = ["blue", "green", "red", "purple", "cyan", "orange",
                  "grey", "pink", "yellow"]

        color_index = 0
        for data_tuple in all_data:
            hist_data, channel_names, space_name = data_tuple
            channels_in_space = hist_data["color channel"].unique()

            for i, channel_key in enumerate(channels_in_space):
                channel_plot_data = hist_data[
                    hist_data["color channel"] == channel_key].copy()
                plt.plot(
                    channel_plot_data["pixel intensity"],
                    channel_plot_data["proportion of pixels (%)"],
                    label=f"{channel_names[i]} ({space_name})",
                    color=colors[color_index],
                )
                color_index += 1

        plt.xlabel("Pixel intensity")
        plt.ylabel("Proportion of pixels (%)")
        plt.legend(loc="center right")
        plt.grid(True)
        plt.title("Color Histograms")
        return fig

    def transform_single_image(self, image_path, args):
        """Transforme une seule image et affiche toutes les
        transformations"""
        # Lire l'image
        rgb_img, _, _ = pcv.readimage(image_path)

        # Créer le masque HSV automatique
        hsv_mask = self.create_hsv_mask(rgb_img)

        # Créer masque pour le blur (on garde la version HSV channel V)
        v_gray = pcv.rgb2gray_hsv(rgb_img=rgb_img, channel="v")
        v_mask = pcv.threshold.otsu(gray_img=v_gray, object_type="dark")

        # Si aucune option n'est spécifiée, activer toutes les transformations
        if not any([args.mask, args.gaussian_blur, args.color_histogram,
                    args.analyze_object, args.roi_objects,
                    args.pseudolandmarks]):
            args.mask = True
            args.gaussian_blur = True
            args.color_histogram = True
            args.analyze_object = True
            args.roi_objects = True
            args.pseudolandmarks = True

        # Collecter toutes les transformations à afficher
        images = []
        titles = []

        # Image originale
        images.append(cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB))
        titles.append("Original")

        # Appliquer les transformations demandées
        if args.mask:
            mask_img = self.apply_mask(rgb_img, hsv_mask)
            images.append(cv2.cvtColor(mask_img, cv2.COLOR_BGR2RGB))
            titles.append("HSV Mask")

        if args.gaussian_blur:
            blur_img = self.gaussian_blur(v_mask)
            images.append(blur_img)
            titles.append("Gaussian Blur")

        if args.analyze_object:
            roi_img = self.roi_analysis(rgb_img, hsv_mask)
            images.append(cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB))
            titles.append("Analyze Object")

        if args.roi_objects:
            analyze_img = self.analyze_object(rgb_img, hsv_mask)
            images.append(cv2.cvtColor(analyze_img, cv2.COLOR_BGR2RGB))
            titles.append("Roi Objects")

        if args.pseudolandmarks:
            landmark_img = self.pseudolandmarks(rgb_img, hsv_mask)
            images.append(cv2.cvtColor(landmark_img, cv2.COLOR_BGR2RGB))
            titles.append("Pseudolandmarks")

        # Créer le subplot principal
        n_images = len(images)
        cols = 3
        rows = (n_images + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        fig.suptitle(f"Transformations: {os.path.basename(image_path)}",
                     fontsize=16)

        # Si une seule ligne, s'assurer que axes est un array
        if rows == 1:
            axes = axes.reshape(1, -1)

        # Afficher toutes les images
        for i, (img, title) in enumerate(zip(images, titles)):
            row = i // cols
            col = i % cols
            axes[row, col].imshow(img, cmap='gray' if len(img.shape) == 2
                                  else None)
            axes[row, col].set_title(title)
            axes[row, col].axis('off')

        # Masquer les sous-plots vides
        for i in range(n_images, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].axis('off')

        plt.tight_layout()
        plt.show(block=False)

        # Afficher l'histogramme séparément si demandé
        if args.color_histogram:
            hist_fig = self.color_histogram(rgb_img, hsv_mask)
            if hist_fig:
                plt.show(block=False)

    def save_transformations(self, image_path, dst_path, args):
        """Sauvegarde toutes les transformations"""
        rgb_img, _, _ = pcv.readimage(image_path)
        # Créer le masque HSV automatique
        hsv_mask = self.create_hsv_mask(rgb_img)
        # Masque pour le blur
        v_gray = pcv.rgb2gray_hsv(rgb_img=rgb_img, channel="v")
        v_mask = pcv.threshold.otsu(gray_img=v_gray, object_type="dark")

        # Configuration pour la sauvegarde
        abs_path = os.path.abspath(dst_path) if dst_path else os.getcwd()
        os.makedirs(abs_path, exist_ok=True)
        pcv.params.debug_outdir = abs_path
        base_name = os.path.basename(image_path)

        # Si aucune option n'est spécifiée, activer toutes les transformations
        if not any([args.mask, args.gaussian_blur, args.color_histogram,
                    args.analyze_object, args.roi_objects,
                    args.pseudolandmarks]):
            args.mask = True
            args.gaussian_blur = True
            args.color_histogram = True
            args.analyze_object = True
            args.roi_objects = True
            args.pseudolandmarks = True

        # Sauvegarder les transformations
        if args.mask:
            mask_image = self.apply_mask(rgb_img, hsv_mask)
            pcv.print_image(mask_image, f"{abs_path}/hsv_mask_{base_name}")

        if args.gaussian_blur:
            gaussian_img = self.gaussian_blur(v_mask)
            pcv.print_image(gaussian_img,
                            f"{abs_path}/gaussian_{base_name}")

        if args.analyze_object:
            shape_img = self.roi_analysis(rgb_img, hsv_mask)
            pcv.print_image(shape_img,
                            f"{abs_path}/analyze_object_{base_name}")

        if args.roi_objects:
            analyze_img = self.analyze_object(rgb_img, hsv_mask)
            pcv.print_image(analyze_img,
                            f"{abs_path}/roi_objects_{base_name}")

        if args.pseudolandmarks:
            landmark_img = self.pseudolandmarks(rgb_img, hsv_mask)
            cv2.imwrite(f"{abs_path}/pseudolandmarks_{base_name}",
                        landmark_img)

        if args.color_histogram:
            color_fig = self.color_histogram(rgb_img, hsv_mask)
            if color_fig:
                color_fig.savefig(f"{abs_path}/color_{base_name}")
                plt.close(color_fig)
