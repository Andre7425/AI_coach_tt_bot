import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer

INPUT_FILE = "data/processed/chunks.json"
OUTPUT_EMBEDDINGS = "data/processed/embeddings.npy"

def main():
    print(f"{'='*60}")
    print("🧠 КРОК 2: ГЕНЕРАЦІЯ ЕМБЕДДИНГІВ (E5-Large)")
    print(f"{'='*60}")
    
    # 1. Читаємо наш новий єдиний JSON файл
    print(f"\n📂 Читаємо файл {INPUT_FILE}...")
    try:
        with open(INPUT_FILE, "r", encoding="utf-8") as f:
            chunks = json.load(f)
    except FileNotFoundError:
        print(f"❌ Помилка: Файл {INPUT_FILE} не знайдено. Запустіть спочатку скрипт 01.")
        return

    print(f"✅ Успішно завантажено {len(chunks)} чанків тексту.")
    
    # 2. Підготовка текстів для моделі
    # СПЕЦИФІКА E5: Модель вимагає префікс 'passage: ' для текстів, які ми кладемо в базу
    texts_to_encode = ["passage: " + item["text"] for item in chunks]
    
    # 3. Завантаження моделі
    MODEL_NAME = "intfloat/multilingual-e5-large"
    device = "cpu"
    
    print(f"\n⏳ Завантажуємо AI-модель '{MODEL_NAME}' (близько 2.2 ГБ)...")
    model = SentenceTransformer(MODEL_NAME, device=device)
    
    # 4. Векторизація
    print(f"\n🚀 Починаємо перетворення тексту на вектори (на {device.upper()})...")
    print("⚠️ Процес може зайняти деякий час (залежить від потужності процесора).")
    
    # normalize_embeddings=True обов'язковий для E5, щоб пошук працював через косинусну відстань
    embeddings = model.encode(
        texts_to_encode, 
        batch_size=16, # Мінімальний батч для економії оперативної пам'яті
        show_progress_bar=True, 
        normalize_embeddings=True
    )
    
    # 5. Збереження результатів
    print("\n💾 Зберігаємо математичні вектори...")
    np.save(OUTPUT_EMBEDDINGS, embeddings)
    
    print(f"✅ Готово! Вектори (розмір {embeddings.shape}) збережено у {OUTPUT_EMBEDDINGS}")
    print("\n➡️ Наступний крок: запустіть скрипт 03 для завантаження бази у Pinecone.")

if __name__ == "__main__":
    main()