import logging
from pathlib import Path
from typing import List, Optional
import re

logger = logging.getLogger(__name__)


# Распознаёт рукописный текст на изображениях с помощью модели TrOCR
class CursiveTextRecognizer:

    DEFAULT_MODEL_NAME = "kazars24/trocr-base-handwritten-ru"

    # Загружает модель TrOCR; model_path — локальный путь или Hugging Face; device — 'cuda'/'cpu'
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        import torch

        self.torch = torch

        source = model_path or self.DEFAULT_MODEL_NAME
        logger.info(f"Loading TrOCR model from: {source}")

        self.processor = TrOCRProcessor.from_pretrained(source)
        self.model = VisionEncoderDecoderModel.from_pretrained(source)

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model.to(self.device)
        self.model.eval()

        logger.info(f"TrOCR ready on {self.device}")

    # Распознаёт текст на одном изображении и возвращает строку
    def recognize_image(self, image_path: Path) -> str:
        from PIL import Image

        image = Image.open(str(image_path)).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)

        with self.torch.no_grad():
            generated_ids = self.model.generate(pixel_values)

        text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return text.strip()

    # Распознаёт текст на каждом изображении из списка и возвращает строки в том же порядке
    def recognize_words(self, image_paths: List[Path]) -> List[str]:
        results = []
        for path in image_paths:
            try:
                word = self.recognize_image(path)
                results.append(word)
                logger.debug(f"  {path.name} -> '{word}'")
            except Exception as e:
                logger.warning(f"  Failed {path.name}: {e}")
                results.append("")
        return results

    # Распознаёт все изображения слов в папке и склеивает результат в одну строку в порядке чтения
    def recognize_folder(self, folder: Path, pattern: str = "cursive_*.jpg") -> str:
        folder = Path(folder)
        if not folder.exists():
            logger.warning(f"Folder not found: {folder}")
            return ""

        files = sorted(folder.glob(pattern), key=_natural_sort_key)
        if not files:
            logger.warning(f"No files in {folder}")
            return ""

        logger.info(f"Recognizing {len(files)} words from {folder.name}")
        words = self.recognize_words(files)

        text = " ".join(w for w in words if w)
        return text


# Возвращает числовой номер из имени файла для корректной сортировки по порядку
def _natural_sort_key(path: Path):
    match = re.search(r'(\d+)(?=\.\w+$)', path.name)
    return int(match.group(1)) if match else 0


# Обходит папки всех учеников, распознаёт рукописный текст и возвращает словарь {имя: текст}
def recognize_cursive_for_all_students(
    cells_root: Path,
    output_report_path: Optional[Path] = None,
    model_path: Optional[str] = None,
) -> dict:
    import json

    cells_root = Path(cells_root)
    if not cells_root.exists():
        logger.error(f"Cells root not found: {cells_root}")
        return {}

    student_folders = sorted([
        p for p in cells_root.iterdir()
        if p.is_dir() and p.name.endswith("_cells")
    ])

    if not student_folders:
        logger.warning(f"No student folders in {cells_root}")
        return {}

    recognizer = CursiveTextRecognizer(model_path=model_path)

    results = {}
    for student_folder in student_folders:
        student_name = student_folder.name[:-len("_cells")]
        cursive_folder = student_folder / "cursive_text_cells"

        if not cursive_folder.exists():
            logger.info(f"  {student_name}: no cursive_text_cells, skipping")
            continue

        text = recognizer.recognize_folder(cursive_folder)
        results[student_name] = text
        logger.info(f"  {student_name}: '{text}'")

    if output_report_path:
        _update_master_report(output_report_path, results)

    return results


# Добавляет поле cursive_text в master_report.json для каждого ученика из словаря recognized
def _update_master_report(report_path: Path, recognized: dict):
    import json

    report_path = Path(report_path)
    if not report_path.exists():
        logger.warning(f"Report not found, creating new: {report_path}")
        data = {"students": {}}
    else:
        with open(report_path, "r", encoding="utf-8") as f:
            data = json.load(f)

    if isinstance(data, list):
        data = {"students": {s.get("student_name", "unknown"): s for s in data}}
    if "students" not in data:
        data = {"students": data}

    students = data["students"]

    for student_name, text in recognized.items():
        if student_name not in students:
            students[student_name] = {}
        students[student_name]["cursive_text"] = text

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.info(f"Updated report: {report_path}")


# Запускает распознавание из командной строки
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Распознавание рукописного текста (TrOCR)")
    parser.add_argument("--cells", default="cells",
                        help="Папка с {prefix}_cells/")
    parser.add_argument("--report", default=None,
                        help="Путь к master_report.json для обновления")
    parser.add_argument("--model", default=None,
                        help="Путь к локально сохранённой модели (опционально)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(message)s')

    results = recognize_cursive_for_all_students(
        cells_root=Path(args.cells),
        output_report_path=Path(args.report) if args.report else None,
        model_path=args.model,
    )

    print("\n=== РЕЗУЛЬТАТЫ ===")
    for name, text in results.items():
        print(f"{name}: {text}")


if __name__ == "__main__":
    main()
