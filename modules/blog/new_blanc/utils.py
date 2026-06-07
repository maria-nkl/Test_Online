import cv2
import numpy as np
from pathlib import Path
from typing import List


# Загружает изображение из файла, поддерживаются PDF и растровые форматы
def load_image(file_path):
    file_path = Path(file_path)

    if file_path.suffix.lower() == '.pdf':
        images = pdf_to_images(file_path, dpi=300)
        if images:
            return images[0]
        else:
            raise ValueError(f"Не удалось извлечь изображение из PDF: {file_path}")
    else:
        image = cv2.imread(str(file_path))
        if image is None:
            raise ValueError(f"Не удалось загрузить изображение: {file_path}")
        return image


# Конвертирует все страницы PDF в список изображений
def pdf_to_images(pdf_path, dpi=300) -> List[np.ndarray]:
    import fitz

    images = []
    doc = fitz.open(pdf_path)

    mat = fitz.Matrix(dpi / 72, dpi / 72)

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=mat)

        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)

        if pix.n == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        images.append(img_array)

    doc.close()
    return images


# Сохраняет изображение по указанному пути
def save_image(image, path):
    cv2.imwrite(str(path), image)


# Уменьшает изображение до заданных максимальных размеров для отображения на экране
def resize_for_display(image, max_width=800, max_height=600):
    height, width = image.shape[:2]

    if width > max_width or height > max_height:
        scale = min(max_width / width, max_height / height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        return cv2.resize(image, (new_width, new_height))

    return image


# Возвращает список поддерживаемых расширений файлов
def get_supported_extensions():
    return ['.pdf', '.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
