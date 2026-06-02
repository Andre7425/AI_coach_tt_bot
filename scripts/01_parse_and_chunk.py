import os
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter

INPUT_DIR = "data/raw_texts"
OUTPUT_FILE = "data/processed/chunks.json"

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)

def process_files():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    all_chunks = []
    chunk_id_counter = 0
    
    print(f"{'='*50}")
    print("🔪 ЗАПУСК ЛІНГВІСТИЧНОГО ЧАНКІНГУ")
    print(f"{'='*50}")

    for filename in os.listdir(INPUT_DIR):
        if not filename.endswith(".txt"):
            continue
            
        filepath = os.path.join(INPUT_DIR, filename)
        
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read().strip()
            
        if not text:
            continue
            
        title = "Unknown Source"
        
        # --- РОЗУМНИЙ ПАРСИНГ ЗАГОЛОВКІВ ---
        
        # 1. Перевіряємо ваш професійний формат (Title: ... ---)
        if text.startswith("Title:"):
            # Розділяємо заголовок і тіло тексту по роздільнику "---"
            parts = text.split("---\n", 1)
            
            if len(parts) == 2:
                header_block = parts[0]
                text = parts[1].strip() # Залишаємо для чанкінгу тільки текст ПІСЛЯ "---"
                
                # Витягуємо Назву та Джерело з блоку заголовка
                extracted_title = ""
                extracted_source = ""
                for line in header_block.split('\n'):
                    if line.startswith("Title:"):
                        extracted_title = line.replace("Title:", "").strip()
                    elif line.startswith("Source:"):
                        extracted_source = line.replace("Source:", "").strip()
                
                # Формуємо красивий заголовок для Pinecone
                if extracted_title and extracted_source:
                    title = f"{extracted_title} ({extracted_source})"
                elif extracted_title:
                    title = extracted_title
                    
        # 2. Перевіряємо наш попередній формат [Джерело: ...]
        elif text.startswith("["):
            lines = text.split('\n')
            if lines[0].startswith("[") and lines[0].endswith("]"):
                title = lines[0][1:-1].replace("Джерело: ", "").strip()
                text = '\n'.join(lines[1:]).strip() # Видаляємо перший рядок з тексту
                
        # -----------------------------------

        # Ріжемо очищений текст на розумні чанки
        chunks = text_splitter.split_text(text)
        
        print(f"📄 Файл {filename}: Знайдено джерело -> '{title[:40]}...' | Нарізано на {len(chunks)} частин.")
        
        # Формуємо правильну структуру для бази
        for chunk in chunks:
            all_chunks.append({
                "id": f"chunk_{chunk_id_counter}",
                "text": chunk,
                "metadata": {
                    "title": title,
                    "source_file": filename
                }
            })
            chunk_id_counter += 1

    # Зберігаємо результат
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=4)
        
    print(f"\n✅ Загалом створено {len(all_chunks)} розумних чанків.")
    print(f"✅ Дані збережено у {OUTPUT_FILE}")

if __name__ == "__main__":
    process_files()