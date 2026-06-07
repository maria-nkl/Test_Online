from transformers import TrOCRProcessor, VisionEncoderDecoderModel

print("📥 Скачиваю модель с Hugging Face (~1.34 ГБ)...")
print("⏱️ Это займёт 1-5 минут в зависимости от интернета")

processor = TrOCRProcessor.from_pretrained("kazars24/trocr-base-handwritten-ru")
model = VisionEncoderDecoderModel.from_pretrained("kazars24/trocr-base-handwritten-ru")

save_path = "modules/blog/new_blanc/model/trocr_ru"
processor.save_pretrained(save_path)
model.save_pretrained(save_path)

print(f"✅ Модель сохранена в: {save_path}")