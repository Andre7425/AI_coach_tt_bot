import os
import json
import numpy as np
import asyncio
from dotenv import load_dotenv
from pinecone import Pinecone

# Налаштування шляхів та назв
CHUNKS_FILE = "data/processed/chunks.json"
EMBEDDINGS_FILE = "data/processed/embeddings.npy"
INDEX_NAME = "tt-knowledge"

BATCH_SIZE = 100
MAX_CONCURRENT_TASKS = 5  # Скільки пакетів відправляти одночасно (щоб не отримати бан від API)

async def upsert_batch_async(index, batch, batch_id):
    """Асинхронна функція для відправки одного пакету векторів"""
    try:
        # Оскільки клієнт Pinecone синхронний, відправляємо його запит у фоновий потік
        await asyncio.to_thread(index.upsert, vectors=batch)
        print(f"✅ Пакет {batch_id:02d} успішно завантажено ({len(batch)} векторів)")
    except Exception as e:
        print(f"❌ Помилка в пакеті {batch_id:02d}: {e}")

async def main_async():
    print(f"{'='*60}")
    print("⚡ КРОК 3: АСИНХРОННЕ ЗАВАНТАЖЕННЯ У PINECONE")
    print(f"{'='*60}")

    # 1. Завантажуємо ключі
    load_dotenv()
    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        print("❌ Помилка: PINECONE_API_KEY не знайдено!")
        return

    # 2. Підключаємось до Pinecone
    print("🔌 Підключаємось до Pinecone...")
    pc = Pinecone(api_key=api_key)
    
    if INDEX_NAME not in pc.list_indexes().names():
        print(f"❌ Помилка: Індекс '{INDEX_NAME}' не знайдено.")
        return
        
    index = pc.Index(INDEX_NAME)

    # 3. Читаємо дані
    print(f"\n📂 Читаємо файли даних...")
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(EMBEDDINGS_FILE)

    # 4. Формуємо загальний список векторів
    all_vectors = []
    for i in range(len(chunks)):
        chunk = chunks[i]
        vector = embeddings[i].tolist()
        metadata = chunk["metadata"].copy()
        metadata["text"] = chunk["text"]
        
        all_vectors.append({
            "id": chunk["id"],
            "values": vector,
            "metadata": metadata
        })

    # 5. Розбиваємо масив на батчі (пакети по 100 штук)
    batches = [all_vectors[i:i + BATCH_SIZE] for i in range(0, len(all_vectors), BATCH_SIZE)]
    print(f"🚀 Сформовано {len(batches)} пакетів. Починаємо паралельне завантаження...")

    # 6. Створюємо семафор для контролю одночасних з'єднань
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_TASKS)

    async def safe_task(batch, batch_id):
        # Цей блок гарантує, що одночасно виконується не більше MAX_CONCURRENT_TASKS запитів
        async with semaphore:
            await upsert_batch_async(index, batch, batch_id)

    # 7. Запускаємо всі задачі паралельно
    tasks = [safe_task(batch, i + 1) for i, batch in enumerate(batches)]
    await asyncio.gather(*tasks)

    print(f"\n{'='*60}")
    print("🎉 ВІТАЮ! Асинхронне завантаження бази знань миттєво завершено.")
    print(f"{'='*60}")

def main():
    # Стандартна точка входу для асинхронного коду в Python
    asyncio.run(main_async())

if __name__ == "__main__":
    main()