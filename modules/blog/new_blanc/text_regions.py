# text_regions.py
import cv2
import numpy as np
from pathlib import Path
from utils import save_image


# Находит прямоугольные области с границами на изображении
def find_text_boxes_direct(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 25, 15)

    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions = []
    height, width = image.shape[:2]
    min_area = width * height * 0.02

    for contour in contours:
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        if len(approx) >= 4:
            x, y, w, h = cv2.boundingRect(approx)
            area = w * h

            if (area > min_area and
                    w > width * 0.15 and h > height * 0.03 and
                    w < width * 0.95 and h < height * 0.95):
                regions.append({
                    'bbox': (x, y, w, h),
                    'area': area,
                    'center_y': y + h / 2
                })

    regions.sort(key=lambda r: r['center_y'])

    return regions


# Классифицирует найденные регионы по их расположению и размеру
def classify_regions(regions, image_shape):
    height, width = image_shape[:2]
    classified = {}

    if not regions:
        return classified

    print(f"Regions for classification: {len(regions)}")

    regions_sorted = sorted(regions, key=lambda r: r['center_y'])

    valid_regions = regions_sorted[:6]

    if len(valid_regions) >= 1:
        classified['student_name'] = valid_regions[0]
        print(f"Region 1: STUDENT NAME")

    if len(valid_regions) >= 2:
        classified['test_title'] = valid_regions[1]
        print(f"Region 2: TEST TITLE")

    if len(valid_regions) >= 3:
        classified['tasks'] = valid_regions[2]
        print(f"Region 3: TASKS")

    if len(valid_regions) >= 4:
        classified['short_answers'] = valid_regions[3]
        print(f"Region 4: SHORT ANSWERS")

    if len(valid_regions) >= 5:
        classified['printed_text'] = valid_regions[4]
        print(f"Region 5: PRINTED TEXT")

    if len(valid_regions) >= 6:
        classified['cursive_text'] = valid_regions[5]
        print(f"Region 6: CURSIVE TEXT")

    if 'tasks' in classified and 'short_answers' in classified:
        tasks_x = classified['tasks']['bbox'][0]
        answers_x = classified['short_answers']['bbox'][0]

        if tasks_x > answers_x:
            classified['tasks'], classified['short_answers'] = classified['short_answers'], classified['tasks']
            print("Swapped TASKS and SHORT_ANSWERS positions")

    return classified


# Рисует найденные регионы на изображении
def draw_regions(image, regions, classified_regions):
    result_image = image.copy()
    height, width = image.shape[:2]

    colors = {
        'student_name': (0, 255, 0),
        'test_title': (0, 0, 255),
        'tasks': (255, 255, 0),
        'short_answers': (255, 0, 255),
        'printed_text': (0, 255, 255),
        'cursive_text': (128, 128, 128)
    }

    labels = {
        'student_name': "NAME",
        'test_title': "TITLE",
        'tasks': "TASKS",
        'short_answers': "ANSWERS",
        'printed_text': "PRINTED",
        'cursive_text': "CURSIVE"
    }

    for i, region in enumerate(regions):
        x, y, w, h = region['bbox']
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (100, 100, 100), 3)
        cv2.putText(result_image, f"#{i + 1}", (x + 5, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)

    for region_type, region in classified_regions.items():
        if region:
            x, y, w, h = region['bbox']
            color = colors[region_type]
            label = labels[region_type]

            cv2.rectangle(result_image, (x, y), (x + w, y + h), color, 6)

            cv2.putText(result_image, label, (x + 10, y + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

    info_text = f"Regions found: {len(regions)} | Classified: {len(classified_regions)}/6"
    cv2.putText(result_image, info_text, (20, height - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)

    return result_image


# Анализирует и визуализирует текстовые регионы на обработанном изображении
def analyze_text_regions(processed_image, debug=True, output_path=None, original_filename=None):

    print("\n=== TEXT REGIONS DETECTION ===")
    print("Looking for 6 bordered regions (excluding top header)...")

    regions = find_text_boxes_direct(processed_image)

    print(f"Total bordered regions found: {len(regions)}")

    if len(regions) > 6:
        print(f"Found {len(regions)} regions, taking 6 largest...")
        regions.sort(key=lambda r: r['area'], reverse=True)
        regions = regions[:6]
        regions.sort(key=lambda r: r['center_y'])

    classified = classify_regions(regions, processed_image.shape)

    print("\n=== REGIONS DETAILS ===")
    for i, region in enumerate(regions[:6]):
        x, y, w, h = region['bbox']
        area_percent = (region['area'] / (processed_image.shape[0] * processed_image.shape[1])) * 100
        print(f"{i + 1}. Position: ({x}, {y}), Size: {w}x{h}, Area: {region['area']} ({area_percent:.1f}%)")

    visualization = draw_regions(processed_image, regions, classified)

    if output_path and original_filename:
        save_detected_regions(processed_image, classified, output_path, original_filename)

    if debug and output_path and original_filename and regions:
        regions_image_path = output_path / f"{original_filename}_regions.jpg"
        save_image(visualization, regions_image_path)
        print(f"Image with regions saved: {regions_image_path}")

    if debug and regions:
        from utils import resize_for_display
        display_img = resize_for_display(visualization, max_width=1000, max_height=800)
        cv2.imshow("Detected Text Regions (6 bordered areas)", display_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    elif debug:
        print("No regions to display!")

    return visualization, regions, classified


# Сохраняет найденные регионы в отдельные папки
def save_detected_regions(image, classified_regions, output_path, original_filename):

    folders = {
        'student_name': 'name',
        'test_title': 'test_text',
        'tasks': 'test_task',
        'short_answers': 'text_answer',
        'printed_text': 'printed_text',
        'cursive_text': 'cursive_text'
    }

    for folder_name in folders.values():
        folder_path = output_path / folder_name
        folder_path.mkdir(exist_ok=True)

    saved_count = 0
    for region_type, region in classified_regions.items():
        if region and region_type in folders:
            x, y, w, h = region['bbox']

            region_image = image[y:y + h, x:x + w]

            folder_name = folders[region_type]
            filename = f"{original_filename}_{region_type}.jpg"
            save_path = output_path / folder_name / filename

            save_image(region_image, save_path)
            print(f"Saved {region_type}: {save_path}")
            saved_count += 1

    print(f"Successfully saved {saved_count} regions to separate folders")


# Сохраняет изображение по указанному пути
def save_image(image, path):
    cv2.imwrite(str(path), image)
