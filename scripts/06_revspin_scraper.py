import os
import time
from curl_cffi import requests
from bs4 import BeautifulSoup
import random

OUTPUT_DIR = "data/raw_texts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Список найпопулярнішого інвентарю (можна розширювати)
TARGET_GEAR = {
    # НАКЛАДКИ (Rubbers)
    "Butterfly Tenergy 05": "https://revspin.net/rubber/butterfly-tenergy-05.html",
    "Butterfly Tenergy 05 FX": "https://revspin.net/rubber/butterfly-tenergy-05-fx.html", # М'якша версія для контролю
    "Butterfly Tenergy 05 Hard": "https://revspin.net/rubber/butterfly-tenergy-05-hard.html", # Жорстка версія для агресивної гри
    "Butterfly Dignics 09c": "https://revspin.net/rubber/butterfly-dignics-09c.html",
    "Butterfly Zyre 03": "https://revspin.net/rubber/butterfly-zyre-03.html", # Новинка 2024 року
    "Butterfly Glayzer": "https://revspin.net/rubber/butterfly-glayzer.html", # Новинка 2024 року
    "Butterfly Glayzer 09c": "https://revspin.net/rubber/butterfly-glayzer-09c.html", # Новинка 2024 року
    "Butterfly Rozena": "https://revspin.net/rubber/butterfly-rozena.html", # Для новачків
    "Nittaku Fastarc G-1": "https://revspin.net/rubber/nittaku-fastarc-g-1.html", # Для новачків
    "Nittaku Hammond Z2": "https://revspin.net/rubber/nittaku-hammond-z2.html",
    "Tibhar Hybrid MK": "https://revspin.net/rubber/tibhar-hybrid-mk.html",
    "Tibhar Evolution EL-P": "https://revspin.net/rubber/tibhar-evolution-el-p.html", # Для захисного стилю гри
    "Tibhar Evolution MX-P": "https://revspin.net/rubber/tibhar-evolution-mx-p.html", # Для захисного стилю гри
    "Tibhar Hybrid K3": "https://revspin.net/rubber/tibhar-hybrid-k3.html",
    "Tibhar Nimbus": "https://revspin.net/rubber/tibhar-nimbus.html",
    "Xiom Vega Pro": "https://revspin.net/rubber/xiom-vega-pro.html",
    "Xiom Jekyll & Hyde V475": "https://revspin.net/rubber/xiom-jekyll-hyde-v475.html", # Новинка 2024 року
    "Xiom Jekyll & Hyde C550": "https://revspin.net/rubber/xiom-jekyll-hyde-c550.html", # Новинка 2024 року
    "Xiom Omega VII Pro": "https://revspin.net/rubber/xiom-omega-vii-pro.html", # Новинка 2024 року
    "Xiom Omega VII Tour": "https://revspin.net/rubber/xiom-omega-vii-tour.html", # Новинка 2024 року
    "Xiom Vega Europe": "https://revspin.net/rubber/xiom-vega-europe.html",
    "Xiom Vega Japan": "https://revspin.net/rubber/xiom-vega-japan.html",
    "Xiom Vega X": "https://revspin.net/rubber/xiom-vega-x.html", # Новинка 2024 року
    "Xiom Vega Pro H": "https://revspin.net/rubber/xiom-vega-pro-h.html", # Новинка 2024 року
    "DHS Hurricane 3 Neo": "https://revspin.net/rubber/dhs-hurricane-3-neo.html",
    "Yasaka Rakza 7": "https://revspin.net/rubber/yasaka-rakza-7.html", # Новинка 2024 року
    "Yasaka Rakza 7 Soft": "https://revspin.net/rubber/yasaka-rakza-7-soft.html", # Новинка 2024 року
    "Victas Curl P1V": "https://revspin.net/pips/victas-curl-p1v.html", # Довгі шипи
    
    # ОСНОВИ (Blades)
    "Butterfly Viscaria": "https://revspin.net/blade/butterfly-viscaria.html",
    "Butterfly Viscaria Super ALC": "https://revspin.net/blade/butterfly-viscaria-super-alc.html", # Новинка 2024 року
    "Butterfly Timo Boll ALC": "https://revspin.net/blade/butterfly-timo-boll-alc.html",
    "Butterfly Jun Mizutani": "https://revspin.net/blade/butterfly-jun-mizutani.html",
    "Butterfly Jun Mizutani Super ZLC": "https://revspin.net/blade/butterfly-jun-mizutani-super-zlc.html", # Новинка 2024 року
    "Butterfly Jun Mizutani ZLC": "https://revspin.net/blade/butterfly-jun-mizutani-zlc.html", # Новинка 2024 року
    "Butterfly Ovtcharov Innerforce ALC": "https://revspin.net/blade/butterfly-dimitrij-ovtcharov-innerforce-alc.html",
    "Butterfly Fan Zhendong ALC": "https://revspin.net/blade/butterfly-fan-zhendong-alc.html",
    "Butterfly Fan Zhendong Super ALC": "https://revspin.net/blade/butterfly-fan-zhendong-super-alc.html", # Новинка 2024 року
    "Butterfly Franziska Innerforce ZLC": "https://revspin.net/blade/butterfly-franziska-innerforce-zlc.html", # Новинка 2024 року
    "Butterfly Freitas ALC": "https://revspin.net/blade/butterfly-freitas-alc.html", # Новинка 2024 року
    "Butterfly Harimoto Innerforce Super ZLC": "https://revspin.net/blade/butterfly-harimoto-innerforce-super-zlc.html", # Новинка 2024 року
    "Butterfly Harimoto Innerforce ZLC": "https://revspin.net/blade/butterfly-harimoto-innerforce-zlc.html", # Новинка 2024 року
    "Butterfly Harimoto Tomokazu Innerforce ALC": "https://revspin.net/blade/butterfly-harimoto-tomokazu-innerforce-alc.html", # Новинка 2024 року
    "Butterfly Lin Yun-Ju Super ZLC": "https://revspin.net/blade/butterfly-lin-yun-ju-super-zlc.html", # Новинка 2024 року
    "Butterfly Liu Shiwen": "https://revspin.net/blade/butterfly-liu-shiwen.html", # Новинка 2024 року
    "Butterfly Zhang Jike Super ZLC": "https://revspin.net/blade/butterfly-zhang-jike-super-zlc.html", # Новинка 2024 року
    "Butterfly Zhang Jike ALC": "https://revspin.net/blade/butterfly-zhang-jike-alc.html", # Новинка 2024 року
    "Butterfly Marcos Freitas ALC": "https://revspin.net/blade/butterfly-marcos-freitas-alc.html", # Новинка 2024 року
    "Butterfly Korbel SK7": "https://revspin.net/blade/butterfly-korbel-sk7.html", # Класика для атакуючих гравців
    "Butterfly Petr Korbel": "https://revspin.net/blade/butterfly-petr-korbel.html", # Класика для атакуючих гравців
    "Stiga Allround Classic": "https://revspin.net/blade/stiga-allround-classic.html", # Для новачків
    "DHS Hurricane Long 5": "https://revspin.net/blade/dhs-hurricane-long-5.html",
    "DHS Power G PG7": "https://revspin.net/blade/dhs-power-g-pg7.html", # Для захисту
    "Donic Defplay Senso": "https://revspin.net/blade/donic-defplay-senso-v3.html", # Для захисту
    "Butterfly Diode V": "https://revspin.net/blade/butterfly-diode-v.html" # Для захисту
}

def scrape_revspin_reviews(name, url, max_reviews=15):
    print(f"🔄 Парсимо: {name}...")
    
    try:
        # МАГІЯ ТУТ: параметр impersonate="chrome" ідеально підробляє SSL-відбиток
        response = requests.get(url, impersonate="chrome", timeout=15)
        
        if response.status_code != 200:
            print(f"❌ Помилка: Сервер повернув статус {response.status_code}")
            return
            
    except Exception as e:
        print(f"❌ Помилка завантаження {name}: {e}")
        return

    soup = BeautifulSoup(response.text, 'html.parser')
    
    # Шукаємо блоки з відгуками
    review_blocks = soup.select('.review-text') 
    
    if not review_blocks:
        review_blocks = soup.find_all('div', itemprop='reviewBody')

    reviews_text = []
    for idx, block in enumerate(review_blocks):
        if idx >= max_reviews:
            break
            
        text = block.get_text(separator=' ', strip=True)
        if len(text) > 50: 
            reviews_text.append(text)

    if reviews_text:
        save_to_file(name, reviews_text)
    else:
        print(f"⚠️ Не знайдено жодного відгуку для {name}. Можливо, змінилася верстка сайту.")

def save_to_file(name, reviews):
    safe_name = name.replace(' ', '_').lower()
    filepath = os.path.join(OUTPUT_DIR, f"revspin_{safe_name}.txt")
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"[Джерело: Відгуки користувачів Revspin на {name}]\n\n")
        
        for i, review in enumerate(reviews, 1):
            f.write(f"Відгук {i}:\n{review}\n\n")
            f.write("-" * 40 + "\n\n")
            
    print(f"✅ Збережено {len(reviews)} відгуків у файл {filepath}")

def main():
    print(f"{'='*60}")
    print("🕷️ ЗАПУСК ПАВУКА ДЛЯ ЗБОРУ ДАНИХ З REVSPIN (cURL-cffi edition)")
    print(f"{'='*60}\n")
    
    for name, url in TARGET_GEAR.items():
        scrape_revspin_reviews(name, url, max_reviews=15)
        
        sleep_time = random.uniform(3.0, 7.0)
        time.sleep(sleep_time)
        
    print("\n🎉 Збір даних успішно завершено! Перевірте папку data/raw_texts/")

if __name__ == "__main__":
    main()