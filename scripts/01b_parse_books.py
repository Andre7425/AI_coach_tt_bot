import os
import pandas as pd
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup

BOOKS_DIR = "data/books"
OUTPUT_FILE = "data/processed/books_chunks.parquet"

# Налаштування чанкінгу (можемо зробити шматки трохи більшими для книг)
CHUNK_WORDS = 150  
OVERLAP = 30       

def parse_epub(filepath):
    """Витягує текст із файлу EPUB, очищаючи його від HTML-тегів."""
    print(f"📖 Читаємо EPUB: {os.path.basename(filepath)}")
    book = epub.read_epub(filepath)
    
    # Спробуємо дістати офіційну назву з метаданих, якщо ні - беремо ім'я файлу
    title_metadata = book.get_metadata('DC', 'title')
    book_title = title_metadata[0][0] if title_metadata else os.path.basename(filepath).replace('.epub', '')
    
    full_text = ""
    # Проходимося по всіх розділах (документах) всередині EPUB
    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
            # BeautifulSoup витягує чистий текст із HTML
            soup = BeautifulSoup(item.get_body_content(), 'lxml')
            text = soup.get_text(separator=' ', strip=True)
            if len(text) > 100: # Ігноруємо порожні сторінки або обкладинки
                full_text += text + " "
                
    return book_title, full_text

def parse_txt_book(filepath):
    """Читає книгу у форматі TXT (назву беремо з імені файлу)."""
    print(f"📄 Читаємо TXT: {os.path.basename(filepath)}")
    book_title = os.path.basename(filepath).replace('.txt', '').replace('_', ' ')
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        full_text = f.read()
        
    return book_title, full_text

def chunk_text(text, book_title):
    """Розбиває текст на чанки з нахлестом."""
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), CHUNK_WORDS - OVERLAP):
        chunk_words = words[i:i + CHUNK_WORDS]
        if len(chunk_words) < 20 and len(chunks) > 0:
            continue
            
        chunk_text = " ".join(chunk_words)
        
        # Додаємо назву книги до кожного чанка (щоб вектор "знав", звідки це)
        enriched_text = f"[Книга: {book_title}] {chunk_text}"
        
        chunks.append({
            "title": book_title,
            "category": "Book / Theory",
            "source": "Library",
            "text": enriched_text
        })
        
    return chunks

def main():
    print("=== КРОК 1b: Парсинг та Чанкінг КНИГ ===")
    all_chunks = []
    
    if not os.path.exists(BOOKS_DIR):
        print(f"❌ Папку {BOOKS_DIR} не знайдено! Створіть її та покладіть туди книги.")
        return
        
    # Проходимося по папці з книгами
    for filename in os.listdir(BOOKS_DIR):
        filepath = os.path.join(BOOKS_DIR, filename)
        book_title, body_text = None, None
        
        if filename.endswith(".epub"):
            book_title, body_text = parse_epub(filepath)
        elif filename.endswith(".txt"):
            book_title, body_text = parse_txt_book(filepath)
            
        if book_title and body_text:
            file_chunks = chunk_text(body_text, book_title)
            all_chunks.extend(file_chunks)
            print(f"✅ Готово: '{book_title}' розбито на {len(file_chunks)} чанків.")

    # Зберігаємо у новий Parquet-файл (окремо від статей)
    df = pd.DataFrame(all_chunks)
    if not df.empty:
        df.to_parquet(OUTPUT_FILE)
        print(f"\n🚀 Успіх! Згенеровано {len(df)} книжкових чанків. Збережено у {OUTPUT_FILE}")
    else:
        print("\n⚠️ Не знайдено жодного тексту для збереження.")

if __name__ == "__main__":
    main()