import os
import asyncio
import numpy as np
import pandas as pd
from tqdm.asyncio import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone

# Завантажуємо API ключ з файлу .env
load_dotenv()

# НАЛАШТУВАННЯ
INDEX_NAME = "tt-knowledge"  # Впишіть сюди назву вашого нового індексу
BATCH_SIZE = 100             # Пакуємо по 100 векторів за раз
MAX_CONCURRENT_REQUESTS = 5  # Одночасно не більше 5 запитів до безкоштовного сервера

DATASET_FILE = "data/processed/final_dataset.parquet"
EMBEDDINGS_FILE = "data/processed/embeddings.npy"

pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

async def upsert_batch(index, batch, sem):
    """Асинхронно відправляє батч у Pinecone, використовуючи семафор для лімітів."""
    async with sem:
        await asyncio.to_thread(index.upsert, vectors=batch)

async def main():
    print("=== КРОК 3: Завантаження бази знань у Pinecone ===")
    
    # 1. Перевірка індексу
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    if INDEX_NAME not in existing_indexes:
        print(f"❌ Помилка: Індекс '{INDEX_NAME}' не знайдено!")
        print("Будь ласка, створіть його в панелі Pinecone з розмірністю 1024.")
        return
        
    index = pc.Index(INDEX_NAME)
    
    # 2. Читання локальних даних
    print("\nЧитаємо вектори та тексти з диска...")
    df = pd.read_parquet(DATASET_FILE)
    embeddings = np.load(EMBEDDINGS_FILE)
    
    # 3. Підготовка даних для формату Pinecone
    print("Формуємо об'єкти для завантаження...")
    all_vectors = []
    for i, row in df.iterrows():
        # Pinecone вимагає: id (строка), values (список чисел), metadata (словник)
        vector_id = f"chunk_{i}"
        vector_values = embeddings[i].tolist()
        
        # Метадані - це те, що бот отримає разом із вектором (сам текст + звідки він)
        metadata = {
            "title": str(row.get('title', 'Unknown')),
            "category": str(row.get('category', 'Unknown')),
            "source": str(row.get('source', 'Unknown')),
            "text": str(row.get('text', ''))
        }
        all_vectors.append({"id": vector_id, "values": vector_values, "metadata": metadata})

    # Розбиваємо масив на батчі (по 100)
    batches = [all_vectors[i:i + BATCH_SIZE] for i in range(0, len(all_vectors), BATCH_SIZE)]
    
    # 4. Асинхронне завантаження
    print(f"\nПідготовлено {len(batches)} батчів. Починаємо мережеву відправку...")
    sem = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    tasks = [upsert_batch(index, batch, sem) for batch in batches]
    
    # Запускаємо всі задачі з прогрес-баром
    for f in tqdm.as_completed(tasks, total=len(tasks), desc="Uploading"):
        await f
        
    print("\n✅ Всі дані успішно завантажені!")
    stats = index.describe_index_stats()
    print(f"Статистика індексу в Pinecone: {stats}")

if __name__ == "__main__":
    asyncio.run(main())