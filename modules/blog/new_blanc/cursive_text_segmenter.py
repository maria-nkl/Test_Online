import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple
import logging
import glob

logger = logging.getLogger(__name__)


FORM_WIDTH_MM = 190
WORD_GAP_MM = 3.0
WORD_PADDING_MM = 2.0
FALLBACK_LINE_SPACING_MM = 6.0

LINE_BUCKET_RATIO = 1/3
LINE_MIN_GAP_RATIO = 0.6
LINE_ASSIGN_RATIO = 0.8
LINE_MIN_COMPONENTS = 3

MIN_COMPONENT_AREA = 15
MIN_WORD_WIDTH = 20
MIN_WORD_HEIGHT = 15


# Определяет внутренние границы рамки бланка по плотным горизонтальным и вертикальным полосам
def find_frame_bounds(gray, h, w):
    _, bf = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
    rs = np.sum(bf, axis=1) / 255
    cs = np.sum(bf, axis=0) / 255

    dense_rows = [y for y in range(h) if rs[y] > w * 0.4]
    dense_cols = [x for x in range(w) if cs[x] > h * 0.4]

    if not dense_rows:
        return 8, h - 8, 8, w - 8

    clusters = []
    s = dense_rows[0]; p = dense_rows[0]
    for y in dense_rows[1:]:
        if y - p > 5:
            clusters.append((s, p))
            s = y
        p = y
    clusters.append((s, p))

    top = clusters[0][1] + 5
    bot = clusters[-1][0] - 5
    left_cands = [x for x in dense_cols if x < w // 2]
    right_cands = [x for x in dense_cols if x > w // 2]
    left = (max(left_cands) + 5) if left_cands else 8
    right = (min(right_cands) - 5) if right_cands else w - 8

    return max(top, 5), min(bot, h - 5), max(left, 5), min(right, w - 5)


# Бинаризует изображение и удаляет линии разлиновки и мелкий шум
def build_clean_mask(img):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 10
    )

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.25), 1))
    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    h_lines_dilated = cv2.dilate(
        h_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    )
    no_lines = cv2.subtract(binary, h_lines_dilated)

    v_open = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 4))
    text_only = cv2.morphologyEx(no_lines, cv2.MORPH_OPEN, v_open)

    return text_only


# Находит медианное расстояние между строками разлиновки в пикселях; возвращает None если строки не найдены
def find_line_spacing(gray, h, w):
    edges = cv2.Canny(gray, 30, 120)
    for thr_pct in [0.35, 0.2, 0.12]:
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=int(w * thr_pct),
            minLineLength=w * thr_pct,
            maxLineGap=50
        )
        ys = []
        if lines is not None:
            for l in lines:
                x1, y1, x2, y2 = l[0]
                if abs(y2 - y1) < 8:
                    ys.append(int((y1 + y2) / 2))
        ys = sorted(set(ys))
        dedup = []
        for y in ys:
            if not dedup or abs(y - dedup[-1]) > 15:
                dedup.append(y)
        if len(dedup) >= 3:
            diffs = [dedup[i + 1] - dedup[i] for i in range(len(dedup) - 1)]
            return int(np.median(diffs))
    return None


# Выделяет связные компоненты внутри рамки и возвращает список с их координатами
def extract_components(img):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    clean = build_clean_mask(img)
    top, bot, left, right = find_frame_bounds(gray, h, w)
    inside = np.zeros_like(clean)
    inside[top:bot, left:right] = clean[top:bot, left:right]

    n, labels, stats, _ = cv2.connectedComponentsWithStats(inside, 8)

    comps = []
    for i in range(1, n):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        cw = stats[i, cv2.CC_STAT_WIDTH]
        ch = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        if area < MIN_COMPONENT_AREA:
            continue
        if cw > w * 0.3 and ch < 8:
            continue
        comps.append({
            'x': x, 'y': y, 'w': cw, 'h': ch,
            'cx': x + cw / 2, 'cy': y + ch / 2,
            'r': x + cw, 'b': y + ch
        })
    return comps


# Группирует компоненты в строки на основе гистограммы вертикальных координат центров
def cluster_into_rows(comps, line_spacing):
    if not comps:
        return []

    bucket = max(int(line_spacing * LINE_BUCKET_RATIO), 5)
    hist = {}
    for c in comps:
        b = int(c['cy'] / bucket)
        hist[b] = hist.get(b, 0) + 1

    sorted_buckets = sorted(hist.items(), key=lambda kv: -kv[1])

    line_centers = []
    min_gap = line_spacing * LINE_MIN_GAP_RATIO
    for b, count in sorted_buckets:
        center = (b + 0.5) * bucket
        if any(abs(center - lc) < min_gap for lc in line_centers):
            continue
        if count >= LINE_MIN_COMPONENTS:
            line_centers.append(center)

    line_centers.sort()

    if not line_centers:
        return [comps]

    rows = [[] for _ in line_centers]
    max_dist = line_spacing * LINE_ASSIGN_RATIO
    for c in comps:
        dists = [abs(c['cy'] - lc) for lc in line_centers]
        best = dists.index(min(dists))
        if dists[best] < max_dist:
            rows[best].append(c)

    return [r for r in rows if r]


# Объединяет компоненты одной строки в слова по горизонтальному расстоянию между ними
def group_into_words(row_comps, word_gap_px):
    if not row_comps:
        return []

    comps = sorted(row_comps, key=lambda c: c['x'])
    words = []
    cur_group = [comps[0]]
    cur_right = comps[0]['r']

    for c in comps[1:]:
        gap = c['x'] - cur_right
        if gap < word_gap_px:
            cur_group.append(c)
            cur_right = max(cur_right, c['r'])
        else:
            words.append(cur_group)
            cur_group = [c]
            cur_right = c['r']
    words.append(cur_group)
    return words


# Вычисляет общий ограничивающий прямоугольник для группы компонентов
def group_to_bbox(group):
    x = min(c['x'] for c in group)
    y = min(c['y'] for c in group)
    r = max(c['r'] for c in group)
    b = max(c['b'] for c in group)
    return (x, y, r - x, b - y)


# Находит координаты всех слов на изображении в порядке чтения слева направо и сверху вниз
def find_word_bboxes(image) -> List[Tuple[int, int, int, int]]:
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    px_per_mm = w / FORM_WIDTH_MM
    word_gap_px = max(int(px_per_mm * WORD_GAP_MM), 10)
    pad = max(int(px_per_mm * WORD_PADDING_MM), 2)

    line_spacing = find_line_spacing(gray, h, w)
    if line_spacing is None:
        line_spacing = int(px_per_mm * FALLBACK_LINE_SPACING_MM)

    comps = extract_components(image)
    row_clusters = cluster_into_rows(comps, line_spacing)

    row_clusters.sort(
        key=lambda r: sum(c['cy'] for c in r) / len(r) if r else 0
    )

    all_boxes = []
    for row_comps in row_clusters:
        groups = group_into_words(row_comps, word_gap_px)
        boxes = []
        for g in groups:
            x, y, cw, ch = group_to_bbox(g)
            if cw < MIN_WORD_WIDTH or ch < MIN_WORD_HEIGHT:
                continue
            nx = max(0, x - pad)
            ny = max(0, y - pad)
            nr = min(w, x + cw + pad)
            nb = min(h, y + ch + pad)
            boxes.append((nx, ny, nr - nx, nb - ny))
        boxes.sort(key=lambda b: b[0])
        all_boxes.extend(boxes)

    return all_boxes


# Вырезает слова по координатам и сохраняет каждое в отдельный файл с нумерацией
def save_words(image, boxes, output_folder: Path, prefix: str = "cursive"):
    output_folder.mkdir(parents=True, exist_ok=True)

    saved = 0
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        word_img = image[y:y + h, x:x + w]
        if word_img.size > 0:
            filename = f"{prefix}_{i:03d}.jpg"
            cv2.imwrite(str(output_folder / filename), word_img)
            saved += 1

    logger.info(f"Saved {saved} words to {output_folder}")
    return saved


# Сохраняет отладочное изображение с обведёнными и пронумерованными словами
def save_debug_words(image, boxes, path: Path):
    vis = image.copy()
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(vis, str(i), (x + 3, y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), vis)


# Обрабатывает список изображений с рукописным текстом и сохраняет вырезанные слова в папки клеток
def process_cursive_text_files(files, config):
    logger.info(f"\n=== PROCESSING CURSIVE TEXT FILES: {len(files)} files ===")

    for file_path in files:
        logger.info(f"\n--- Processing: {file_path.name} ---")

        image = cv2.imread(str(file_path))
        if image is None:
            logger.error(f"Failed to load: {file_path}")
            continue

        prefix = file_path.stem.replace("_cursive_text", "").rstrip("_")

        boxes = find_word_bboxes(image)
        logger.info(f"Found {len(boxes)} words")

        debug_path = (Path(config.OUTPUT_DEBUG_BASE) /
                      f"{prefix}_debug" / "cursive_text_cells.jpg")
        save_debug_words(image, boxes, debug_path)

        cells_path = (Path(config.OUTPUT_CELLS_BASE) /
                      f"{prefix}_cells" / "cursive_text_cells")
        save_words(image, boxes, cells_path, f"cursive_{prefix}")


# Запускает сегментацию рукописного текста для всех файлов из папки out/cursive_text/
def main():
    class Config:
        INPUT_BASE = "out"
        OUTPUT_CELLS_BASE = "cells"
        OUTPUT_DEBUG_BASE = "cells_debug"

    config = Config()
    Path(config.OUTPUT_CELLS_BASE).mkdir(parents=True, exist_ok=True)
    Path(config.OUTPUT_DEBUG_BASE).mkdir(parents=True, exist_ok=True)

    search = Path(config.INPUT_BASE) / "cursive_text" / "*_cursive_text.jpg"
    files = sorted(Path(p) for p in glob.glob(str(search)))

    if not files:
        logger.warning(f"No files found: {search}")
        return

    process_cursive_text_files(files, config)
    logger.info("Cursive text segmentation done")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    main()
