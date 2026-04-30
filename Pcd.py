import cv2
import numpy as np
import matplotlib.pyplot as plt
import logging
import sys
from typing import Tuple, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_image(image_path: str, grayscale: bool = False) -> Optional[np.ndarray]:
    """
    Load image dari file dengan error handling.
    
    Args:
        image_path: Path ke file gambar
        grayscale: Jika True, load sebagai grayscale
    
    Returns:
        Image array atau None jika gagal
    """
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
        if img is None:
            logger.error(f"Gagal membaca gambar: {image_path}")
            return None
        logger.info(f"Berhasil membaca gambar: {image_path} | Shape: {img.shape}")
        return img
    except Exception as e:
        logger.error(f"Error membaca gambar {image_path}: {str(e)}")
        return None


def perform_template_matching(
    img: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.8
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Lakukan template matching pada gambar.
    
    Args:
        img: Gambar utama (grayscale)
        template: Template gambar (grayscale)
        threshold: Threshold untuk pencocokan (0.0-1.0)
    
    Returns:
        Tuple berisi (matching_result, locations)
    """
    if img.shape[0] < template.shape[0] or img.shape[1] < template.shape[1]:
        logger.warning("Template lebih besar dari gambar utama!")
        return None, None
    
    res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    loc = np.where(res >= threshold)
    
    match_count = len(loc[0])
    logger.info(f"Ditemukan {match_count} match(es) dengan threshold {threshold}")
    
    return res, loc


def draw_matches(
    img: np.ndarray,
    locations: np.ndarray,
    template_shape: Tuple[int, int],
    color: Tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2
) -> np.ndarray:
    """
    Gambar kotak pada lokasi matching.
    
    Args:
        img: Gambar asli
        locations: Lokasi matching hasil dari np.where
        template_shape: Shape dari template (height, width)
        color: BGR color untuk kotak
        thickness: Ketebalan garis
    
    Returns:
        Gambar dengan kotak matching
    """
    img_result = img.copy()
    h, w = template_shape
    
    for pt in zip(*locations[::-1]):
        cv2.rectangle(
            img_result,
            pt,
            (pt[0] + w, pt[1] + h),
            color,
            thickness
        )
    
    return img_result


def visualize_results(
    original_img: np.ndarray,
    template: np.ndarray,
    result_img: np.ndarray,
    match_count: int
) -> None:
    """
    Visualisasi hasil template matching dengan matplotlib.
    
    Args:
        original_img: Gambar utama (BGR)
        template: Template gambar (grayscale)
        result_img: Gambar hasil matching (BGR)
        match_count: Jumlah match yang ditemukan
    """
    fig = plt.figure(figsize=(15, 5))
    
    # Plot 1: Gambar Utama
    plt.subplot(1, 3, 1)
    plt.title("Gambar Utama")
    plt.imshow(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    
    # Plot 2: Template
    plt.subplot(1, 3, 2)
    plt.title("Template")
    plt.imshow(template, cmap="gray")
    plt.axis("off")
    
    # Plot 3: Hasil Matching
    plt.subplot(1, 3, 3)
    plt.title(f"Hasil Matching (Found: {match_count} matches)")
    plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    
    plt.tight_layout()
    plt.show()


def main(
    image_path: str = "images.png",
    template_path: str = "images.jpg",
    threshold: float = 0.8
) -> None:
    """
    Main function untuk template matching.
    
    Args:
        image_path: Path ke gambar utama
        template_path: Path ke template gambar
        threshold: Threshold untuk pencocokan
    """
    logger.info("=== Template Matching Start ===")
    
    # Load gambar
    img = load_image(image_path, grayscale=False)
    if img is None:
        logger.error("Gagal memulai, gambar utama tidak ditemukan")
        sys.exit(1)
    
    # Load template
    template = load_image(template_path, grayscale=True)
    if template is None:
        logger.error("Gagal memulai, template gambar tidak ditemukan")
        sys.exit(1)
    
    # Convert ke grayscale
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Template matching
    res, loc = perform_template_matching(gray_img, template, threshold)
    if res is None or loc is None:
        logger.error("Gagal melakukan template matching")
        sys.exit(1)
    
    # Draw matches
    h, w = template.shape
    img_result = draw_matches(img, loc, (h, w))
    match_count = len(loc[0])
    
    # Visualisasi
    visualize_results(img, template, img_result, match_count)
    
    logger.info("=== Template Matching Complete ===")


if __name__ == "__main__":
    main()

