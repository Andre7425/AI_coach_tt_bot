import os
from PyPDF2 import PdfReader

# Вкажіть шлях до завантаженого PDF-файлу
PDF_FILE_PATH = "table-tennis-steps-to-success-all-68mb_compress.pdf" 
# Файл, який ми створимо для бази знань
OUTPUT_TXT_PATH = "data/raw_texts/book2_coaching_tt.txt"

def convert_pdf_to_txt():
    print(f"📖 Відкриваємо файл: {PDF_FILE_PATH}...")
    
    try:
        reader = PdfReader(PDF_FILE_PATH)
        total_pages = len(reader.pages)
        print(f"Знайдено сторінок: {total_pages}")
        
        with open(OUTPUT_TXT_PATH, "w", encoding="utf-8") as f:
            # Додаємо наш стандартний тег джерела
            f.write("[Джерело: Книга Coaching Table Tennis (242 сторінки)]\n\n")
            
            for i in range(total_pages):
                page = reader.pages[i]
                text = page.extract_text()
                
                if text:
                    # Очищаємо текст від зайвих розривів рядків
                    clean_text = text.replace('\n', ' ')
                    f.write(clean_text + "\n\n")
                    
        print(f"✅ Успішно збережено у {OUTPUT_TXT_PATH}")
        
    except FileNotFoundError:
        print("❌ Помилка: PDF файл не знайдено. Перевірте назву та шлях.")
    except Exception as e:
        print(f"❌ Виникла помилка: {e}")

if __name__ == "__main__":
    convert_pdf_to_txt()