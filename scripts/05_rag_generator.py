import os
from google import genai
from google.genai import types
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# 1. Завантажуємо змінні середовища (ключі)
load_dotenv()

# 2. Налаштовуємо новий Gemini API
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("❌ Ключ GEMINI_API_KEY не знайдено у файлі .env!")

# Ініціалізуємо новий клієнт
client = genai.Client(api_key=GEMINI_API_KEY)

# 3. Налаштовуємо Pinecone та пошукову модель E5
INDEX_NAME = "tt-knowledge"
MODEL_NAME = "intfloat/multilingual-e5-large"

print("⏳ Завантажуємо AI-модель пошуку (E5-Large)...")
search_model = SentenceTransformer(MODEL_NAME, device="cpu")

print("🔌 Підключаємось до Pinecone...")
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index = pc.Index(INDEX_NAME)
print("✅ Система RAG повністю готова!\n")

def ask_ai_coach(user_query):
    """Шукає інформацію в Pinecone та генерує відповідь через новий Gemini API."""
    
    # --- ЕТАП 1: ПОШУК (RETRIEVAL) ---
    formatted_query = f"query: {user_query}"
    query_vector = search_model.encode(formatted_query, normalize_embeddings=True).tolist()
    
    results = index.query(
        vector=query_vector,
        top_k=8, # Збільшуємо з 4 до 8, щоб бот бачив більше книги
        include_metadata=True
    )
    
    # Збираємо знайдений текст
    context_texts = []
    for match in results.matches:
        title = match.metadata.get('title', 'Unknown')
        text = match.metadata.get('text', '')
        context_texts.append(f"Джерело [{title}]: {text}")
        
    full_context = "\n\n".join(context_texts)
    
    # --- ЕТАП 2: ГЕНЕРАЦІЯ (GENERATION) ---
    prompt = f"""
    Ти — професійний тренер з настільного тенісу високої кваліфікації.
    Твоє завдання — давати впевнені, чіткі та структуровані інструкції українською мовою.
    
    ПРАВИЛА ПРОФЕСІОНАЛА:
    1. Інвентар та специфіка: Коли питання стосується ракеток, накладок чи конкретних тактик, спирайся ГОЛОВНИМ ЧИНОМ на наданий Context. Вказуй джерела (наприклад: "Як зазначено в книзі Ларрі Ходжеса...").
    2. Базова техніка: Якщо питання стосується базової біомеханіки (як правильно зробити топспін, підрізку тощо), а в контексті не вистачає деталей, ВИКОРИСТОВУЙ свій інтелект та загальні знання про настільний теніс, щоб дати ідеальну покрокову інструкцію. 
    3. Заборона скиглення: Ніколи не пиши "у наданому контексті немає повної інформації". Справжній тренер просто бере і пояснює, як треба робити. Будь впевненим і конкретним.

    CONTEXT:
    {full_context}

    QUESTION:
    {user_query}
    """
    
    # Використовуємо стабільнішу версію 2.0 та збільшуємо ліміт токенів
    response = client.models.generate_content(
        model='gemini-flash-latest', 
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2, 
            top_p=0.95,
            max_output_tokens=4096, # Збільшено з 2048 до 4096
        )
    )
    return response.text

def main():
    print(f"{'='*60}")
    print("🏓 ВАШ ПЕРСОНАЛЬНИЙ AI-ТРЕНЕР З НАСТІЛЬНОГО ТЕНІСУ")
    print("Введіть 'exit' або 'quit' для виходу.")
    print(f"{'='*60}")
    
    while True:
        user_query = input("\nВаше запитання: ")
        if user_query.lower() in ['exit', 'quit']:
            print("До зустрічі!")
            break
            
        if not user_query.strip():
            continue
            
        try:
            print("🧠 Тренер думає...")
            answer = ask_ai_coach(user_query)
            print("\n🎾 ВІДПОВІДЬ ТРЕНЕРА:")
            print(answer)
            print(f"\n{'-'*60}")
        except Exception as e:
            print(f"❌ Виникла помилка: {e}")

if __name__ == "__main__":
    main()