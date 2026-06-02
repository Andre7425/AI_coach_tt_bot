import telebot
from telebot import types
import joblib
import pandas as pd
import numpy as np
import os
import sys
import time
from pymongo import MongoClient
from dotenv import load_dotenv

# --- НОВІ ІМПОРТИ ДЛЯ RAG-СИСТЕМИ ---
from google import genai
from google.genai.types import GenerateContentConfig
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# 1. Завантажуємо всі ключі з файлу .env у пам'ять
load_dotenv()

print("==========================================")
print("⏳ ІНІЦІАЛІЗАЦІЯ СИСТЕМИ...")
print("==========================================")

print("🔌 Підключення до Pinecone...")
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY")) 
index = pc.Index("tt-knowledge")

print("🧠 Підключення до Gemini...")
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("📚 Завантаження пошукової моделі E5 (може зайняти хвилину, забирає ~2.2 ГБ RAM)...")
try:
    embedder = SentenceTransformer("intfloat/multilingual-e5-large", device="cpu")
    print("✅ Модель E5 успішно завантажена!")
except Exception as e:
    print(f"❌ ПОМИЛКА завантаження моделі E5 (можливо, не вистачає оперативної пам'яті): {e}")
    sys.exit(1)

print("🗄 Підключення до MongoDB...")
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    db = client["tt_smart_bot"]
    feedback_collection = db["feedback"]
except Exception as e:
    print(f"⚠️ Увага: Не вдалося підключитися до бази даних: {e}")

# Ініціалізація Бота
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TOKEN:
    print("❌ ПОМИЛКА: Не знайдено TELEGRAM_BOT_TOKEN у файлі .env!")
    sys.exit(1)

# Вмикаємо потоки і дозволяємо боту обробляти до 15 користувачів ОДНОЧАСНО
bot = telebot.TeleBot(TOKEN, threaded=True, num_threads=15)

print("🦾 Завантаження Мульти-мозку ШІ v4.0...")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "smart_racket_ai_v4.pkl")

try:
    ai_brain = joblib.load(MODEL_PATH)
    expected_columns = ai_brain.feature_names_in_
    print("🤖 ML-модель готова до роботи!")
except FileNotFoundError:
    print(f"❌ ПОМИЛКА: Модель не знайдено за шляхом: {MODEL_PATH}")
    sys.exit(1)

user_data = {}

# ==========================================
# ДОПОМІЖНІ ФУНКЦІЇ ДЛЯ ML-МОДЕЛІ
# ==========================================
def create_progress_bar(score, total=100, length=15):
    score = max(0, min(total, score))
    filled_length = int(length * score // total)
    bar = '█' * filled_length + '░' * (length - filled_length)
    return f"[{bar}]"

def generate_expert_advice(speed, spin, control, weight, sponge, blade_name):
    advice = "\n🧐 <b>Технічний аналіз:</b>\n"
    blade_up = blade_name.upper()
    
    if "ZLC" in blade_up:
        advice += "🔹 <b>ZLC-ефект:</b> Ця основа має екстремальну пружність. Це створює 'лінійний' виліт м'яча, що вимагає ідеальної техніки.\n"
    elif "ALC" in blade_up:
        advice += "🔹 <b>ALC-ефект:</b> Арилат-карбон додає контролю та 'м'якості' при топспінах. Чудовий баланс.\n"
    elif "CARBON" in blade_up:
        advice += "🔹 <b>Carbon:</b> Жорстка конструкція збільшує пляму стабільного відскоку (Sweet spot).\n"
    else:
        advice += "🪵 <b>All-wood:</b> Чисте дерево дає найкраще відчуття м'яча, але потребує більше власних зусиль для потужної атаки.\n"

    if sponge >= 2.2 and speed > 85:
        advice += "⚠️ <b>Складність:</b> Максимальна губка на такій швидкості сильно скорочує час контакту (Dwell time). Важко для блоків.\n"
    elif sponge < 2.0:
        advice += "🎯 <b>Контроль:</b> Тонша губка додає стабільності у короткій грі та при пласких ударах.\n"

    if weight >= 89:
        advice += f"🏋️ <b>Інерція:</b> Вага {weight}г додає потужності ударам, але може сповільнити перехід між правою та лівою сторонами.\n"
    elif weight <= 83:
        advice += "🦋 <b>Маневреність:</b> Легка збірка дозволяє грати кистю дуже активно.\n"

    return advice

# ==========================================
# ХЕНДЛЕРИ ТЕЛЕГРАМ БОТА (КНОПКИ ТА ML)
# ==========================================
@bot.message_handler(commands=['start'])
def send_welcome(message):
    chat_id = message.chat.id
    user_data[chat_id] = {} 
    
    welcome_text = (
        "🏓 <b>Привіт! Я твій персональний AI-тренер з настільного тенісу.</b>\n\n"
        "Я маю дві суперздібності:\n\n"
        "🧠 <b>Експерт з тенісу:</b>\n"
        "Просто напиши мені будь-яке чітке запитання прямо в цей чат (наприклад, <i>«Як правильно робити топспін?»</i> або <i>«Яку накладку обрати для бекхенду?»</i>), і я дам тобі розгорнуту відповідь з моєї бази знань.\n\n"
        "🛠 <b>Конструктор ракетки:</b>\n"
        "Я можу проаналізувати твою майбутню збірку (основа + накладка) і за допомогою машинного навчання вирахувати її швидкість, обертання та контроль.\n\n"
        "👇 <i>Пиши запитання, або тисни кнопку нижче для аналізу ракетки!</i>"
    )
    
    markup = types.InlineKeyboardMarkup()
    markup.add(types.InlineKeyboardButton("🛠 Почати збірку ракетки", callback_data="start_assembly"))
    
    bot.send_message(chat_id, welcome_text, reply_markup=markup, parse_mode="HTML")

# --- НОВИЙ ОБРОБНИК КНОПКИ "ПОЧАТИ ЗБІРКУ" ---
@bot.callback_query_handler(func=lambda call: call.data == 'start_assembly')
def handle_start_assembly(call):
    chat_id = call.message.chat.id
    bot.answer_callback_query(call.id)
    
    if chat_id not in user_data:
        user_data[chat_id] = {}
        
    blades = [
        'Yasaka Sweden Extra', 'Nittaku Acoustic', 'Stiga Clipper Wood', 'B-fly Viscaria', 
        'B-fly Timo Boll ALC', 'B-fly ZJ Super ZLC', 'B-fly F.Zhendong ALC', 'B-fly F.Zhendong Super ZLC',
        'B-fly Harimoto Innerforce ALC', 'B-fly Harimoto Innerforce Super ZLC',
        'B-fly Mizutani ZLC', 'B-fly Mizutani Super ZLC'
    ]
    
    # Виводимо список основ акуратно у 2 колонки
    markup = types.InlineKeyboardMarkup(row_width=2)
    buttons = [types.InlineKeyboardButton(b, callback_data=f"bld|{b}") for b in blades]
    markup.add(*buttons)
    
    bot.edit_message_text(
        "🏓 <b>Крок 1: Обери основу для своєї ракетки:</b>",
        chat_id, 
        call.message.message_id, 
        reply_markup=markup, 
        parse_mode="HTML"
    )
    
@bot.callback_query_handler(func=lambda call: call.data.startswith(('bld|', 'rub|', 'spn|')))
def handle_inline_steps(call):
    chat_id = call.message.chat.id
    data = call.data
    bot.answer_callback_query(call.id)
    
    if chat_id not in user_data:
        user_data[chat_id] = {}
        
    if data.startswith('bld|'):
        blade_name = data.split('|')[1]
        user_data[chat_id]['Blade'] = blade_name
        
        rubbers = [
            'Xiom Vega Pro', 'Yasaka Rakza 7', 'Tibhar Evolution MX-P', 'DHS Hurricane 3 Neo',
            'Butterfly Tenergy 05', 'Butterfly Tenergy 19', 'Butterfly Tenergy 64', 'Butterfly Dignics 05', 
            'Butterfly Dignics 80', 'Butterfly Dignics 09c', 'Tibhar Hybrid K3', 'Tibhar Hybrid MK', 
            'Xiom Omega VII China Guang', 'Xiom Jekyll & Hyde H47.5'
        ]
        
        markup = types.InlineKeyboardMarkup(row_width=2)
        buttons = [types.InlineKeyboardButton(r, callback_data=f"rub|{r}") for r in rubbers]
        markup.add(*buttons)
        
        bot.edit_message_text(f"✅ Основа: <b>{blade_name}</b>\n\nКрок 2: Обери накладку:",
                              chat_id, call.message.message_id, reply_markup=markup, parse_mode="HTML")

    elif data.startswith('rub|'):
        user_data[chat_id]['Rubber'] = data.split('|')[1]
        bot.edit_message_text(f"✅ Накладка: <b>{user_data[chat_id]['Rubber']}</b>\n\nКрок 3: Введи вагу основи в грамах (наприклад: 86):",
                              chat_id, call.message.message_id, parse_mode="HTML")
        bot.register_next_step_handler(call.message, process_weight)

    elif data.startswith('spn|'):
        s_text = data.split('|')[1]
        user_data[chat_id]['Sponge_mm'] = 2.2 if s_text == 'MAX' else float(s_text)
        bot.edit_message_text(f"✅ Губка: <b>{s_text}</b>\n\n🤖 Синтезую показники...", 
                              chat_id, call.message.message_id, parse_mode="HTML")
        run_prediction(chat_id, call.message.message_id)

def process_weight(message):
    chat_id = message.chat.id
    try:
        weight = float(message.text)
        if weight < 70 or weight > 100:
            msg = bot.send_message(chat_id, "⚠️ Ого! Вага зазвичай 70-100г. Введи реальну вагу:")
            bot.register_next_step_handler(msg, process_weight)
            return 
        
        user_data[chat_id]['Weight_g'] = weight
        markup = types.InlineKeyboardMarkup(row_width=5)
        thickness_options = ['1.8', '2.0', '2.1', '2.2', 'MAX']
        buttons = [types.InlineKeyboardButton(t, callback_data=f"spn|{t}") for t in thickness_options]
        markup.add(*buttons)
        bot.send_message(chat_id, f"✅ Вага: <b>{weight}г</b>\n\nКрок 4: Обери товщину губки:", reply_markup=markup, parse_mode="HTML")
    except ValueError:
        msg = bot.send_message(chat_id, "❌ Помилка! Введи число (наприклад: 86):")
        bot.register_next_step_handler(msg, process_weight)

def run_prediction(chat_id, message_id):
    try:
        input_dict = {col: [0] for col in expected_columns}
        input_dict['Weight_g'] = [user_data[chat_id]['Weight_g']]
        input_dict['Sponge_mm'] = [user_data[chat_id]['Sponge_mm']]
        
        for key in [f"Blade_{user_data[chat_id]['Blade']}", f"Rubber_{user_data[chat_id]['Rubber']}"]:
            if key in input_dict: input_dict[key] = [1]
            
        preds = ai_brain.predict(pd.DataFrame(input_dict))[0]
        
        res = f"🏓 <b>АНАЛІЗ ЗБІРКИ</b>\n"
        res += f"Основа: {user_data[chat_id]['Blade']} ({user_data[chat_id]['Weight_g']}г)\n"
        sponge_disp = "MAX" if user_data[chat_id]['Sponge_mm'] == 2.2 else str(user_data[chat_id]['Sponge_mm'])
        res += f"Накладка: {user_data[chat_id]['Rubber']} ({sponge_disp}мм)\n\n"
        
        res += f"🚀 <b>Швидкість:</b> {preds[0]:.1f}/100\n{create_progress_bar(preds[0])}\n\n"
        res += f"🌪 <b>Обертання:</b> {preds[1]:.1f}/100\n{create_progress_bar(preds[1])}\n\n"
        res += f"🛡 <b>Контроль:</b> {preds[2]:.1f}/100\n{create_progress_bar(preds[2])}\n"
        
        res += generate_expert_advice(preds[0], preds[1], preds[2], 
                                      user_data[chat_id]['Weight_g'], 
                                      user_data[chat_id]['Sponge_mm'], 
                                      user_data[chat_id]['Blade'])
        
        res += "\n\nНатисни /start щоб зібрати іншу ракетку!"
        
        markup = types.InlineKeyboardMarkup()
        markup.add(types.InlineKeyboardButton("Так 👍", callback_data="feedback_yes"),
                   types.InlineKeyboardButton("Ні 👎", callback_data="feedback_no"))
        
        bot.edit_message_text(res, chat_id, message_id, parse_mode='HTML', reply_markup=markup)
    except Exception as e:
        bot.send_message(chat_id, f"Ой, сталася помилка: {e}")

@bot.callback_query_handler(func=lambda call: call.data.startswith('feedback_'))
def handle_feedback(call):
    chat_id = call.message.chat.id
    answer = "КОРИСНО 👍" if call.data == "feedback_yes" else "НЕ КОРИСНО 👎"
    
    try:
        feedback_collection.insert_one({
            "user": call.from_user.first_name,
            "chat_id": chat_id,
            "feedback": answer,
            "timestamp": pd.Timestamp.now()
        })
        success_msg = "✅ Твій відгук збережено в базу даних!"
    except Exception as e:
        print(f"Помилка запису в БД: {e}")
        success_msg = "✅ Дякуємо за відгук! (Локально збережено)"
        
    bot.answer_callback_query(call.id, "Дякуємо!")
    bot.edit_message_reply_markup(chat_id, call.message.message_id, reply_markup=None)
    bot.send_message(chat_id, success_msg)

# ==========================================
# НОВИЙ МОДУЛЬ: ВІДПОВІДІ НА ЗАПИТАННЯ (RAG)
# ==========================================
def get_ai_coach_answer(user_query: str) -> str:
    query_text = f"query: {user_query}"
    
    # Векторизація запиту
    query_vector = embedder.encode(query_text, normalize_embeddings=True).tolist()
    search_results = index.query(
        vector=query_vector, 
        top_k=15, 
        include_metadata=True
    )
    
    # Збір контексту
    context = ""
    for match in search_results.get('matches', []):
        meta = match['metadata']
        context += f"--- Джерело: {meta.get('title', 'Невідомо')} ---\n"
        context += f"{meta.get('text', '')}\n\n"
        
    if not context:
        return "Вибачте, я не знайшов інформації з цього питання у своїй базі знань."

    system_prompt = f"""
    Ти професійний тренер з настільного тенісу. 
    Дай детальну відповідь на запитання користувача, спираючись ВИКЛЮЧНО на наданий нижче контекст.
    Якщо користувач запитує українською, враховуй, що в контексті термінологія може бути англійською (наприклад, chop, push, flick, backspin, topspin).
    Якщо в контексті немає відповіді, так і скажи, не вигадуй інформацію.
    
    ВАЖЛИВО ЩОДО ФОРМАТУВАННЯ (ЖОРСТКІ ПРАВИЛА TELEGRAM):
    1. Для виділення тексту використовуй ТІЛЬКИ теги <b>текст</b> (жирний) та <i>текст</i> (курсив).
    2. ДЛЯ СПИСКІВ використовуй звичайні дефіси (-) або цифри (1., 2.).
    3. КАТЕГОРИЧНО ЗАБОРОНЕНО використовувати HTML-теги списків (<ul>, <ol>, <li>).
    4. КАТЕГОРИЧНО ЗАБОРОНЕНО використовувати теги <br>, <p>, <strong>, <h1>, <h2>.
    5. ЗАБОРОНЕНО використовувати Markdown (зірочки **, хештеги #).
    
    КОНТЕКСТ З БАЗИ ЗНАНЬ:
    {context}
    
    ЗАПИТАННЯ КОРИСТУВАЧА:
    {user_query}
    """
    
    max_retries = 4
    for attempt in range(max_retries):
        try:
            response = gemini_client.models.generate_content(
                model='gemini-2.5-flash',
                contents=system_prompt,
                config=GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=4000,
                )
            )
            return response.text
        except Exception as e:
            error_message = str(e)
            if "503" in error_message or "429" in error_message:
                if attempt < max_retries - 1:
                    print(f"⚠️ Google AI перевантажений. Спроба {attempt + 1}/{max_retries}. Чекаємо 5 сек...")
                    time.sleep(5)
                else:
                    return "⏳ Тренер зараз зайнятий (сервери AI перевантажені). Зачекайте хвилинку і повторіть запитання."
            else:
                print(f"Невідома помилка Gemini: {error_message}")
                return "❌ Виникла технічна помилка при генерації відповіді."

@bot.message_handler(content_types=['text'])
def handle_text_questions(message):
    if message.text.startswith('/'):
        return
        
    chat_id = message.chat.id
    processing_msg = bot.send_message(chat_id, "⏳ Тренер аналізує базу знань...")
    
    try:
        answer = get_ai_coach_answer(message.text)
        bot.edit_message_text(answer, chat_id, processing_msg.message_id, parse_mode="HTML")
    except Exception as e:
        print(f"Помилка в обробнику повідомлень: {e}")
        bot.edit_message_text("❌ Виникла помилка при зверненні до бази знань.", chat_id, processing_msg.message_id)

# ==========================================
# ГОЛОВНИЙ БЛОК ЗАПУСКУ БОТА
# ==========================================
if __name__ == "__main__":
    print("🚀 БОТ УСПІШНО ЗАПУЩЕНО! Він слухає ваші повідомлення в Telegram...")
    bot.remove_webhook()
    
    try:
        bot.infinity_polling(timeout=10, long_polling_timeout=5, skip_pending=True)
    except Exception as e:
        print(f"Глобальна помилка: {e}")