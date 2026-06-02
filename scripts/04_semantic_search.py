import os
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# Завантажуємо ключі
load_dotenv()

INDEX_NAME = "tt-knowledge"
# Використовуємо ту саму модель, якою робили ембеддинги
MODEL_NAME = "intfloat/multilingual-e5-large"

print("⏳ Завантажуємо AI-модель у пам'ять (це займе кілька секунд)...")
# Модель вже закешована на вашому ПК, тому завантажиться швидше
model = SentenceTransformer(MODEL_NAME, device="cpu")

print("🔌 Підключаємось до Pinecone...")
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index = pc.Index(INDEX_NAME)
print("✅ Система готова до роботи!\n")

def search_tennis_knowledge(user_query, top_k=3):
    """Шукає найрелевантніші шматки тексту в базі знань."""
    
    # 1. СПЕЦИФІКА E5: Додаємо префікс 'query: ' до запиту користувача
    formatted_query = f"query: {user_query}"
    
    # 2. Перетворюємо запит на вектор (розмір 1024)
    query_vector = model.encode(formatted_query, normalize_embeddings=True).tolist()
    
    # 3. Мережевий запит до Pinecone
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )
    
    return results.matches

def main():
    # Тестові запитання (українською та англійською!)
    queries = [
        "Яка різниця між накладками Tenergy 05 та Dignics 09c?",
        "How to properly execute a forehand topspin?",
        "Порадьте основу для захисного стилю гри"
    ]
    
    for q in queries:
        print(f"{"="*60}")
        print(f"🎾 ЗАПИТ: {q}")
        print(f"{"="*60}")
        
        matches = search_tennis_knowledge(q, top_k=3)
        
        for i, match in enumerate(matches, 1):
            score = match.score
            meta = match.metadata
            title = meta.get('title', 'Unknown Title')
            text = meta.get('text', '')
            
            # Виводимо лише перші 200 символів тексту, щоб не засмічувати екран
            snippet = text[:200] + "..." if len(text) > 200 else text
            
            print(f"\n[{i}] Точність: {score:.4f} | Джерело: {title}")
            print(f"Текст: {snippet}")
        print("\n")

if __name__ == "__main__":
    main()