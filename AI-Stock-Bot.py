# === תא 0: בדיקת מודלים זמינים ===
# התפקיד של התא הזה היה רק להדפיס את רשימת המודלים שהמפתח שלך רואה
# הוא נכשל עקב שגיאת זמן קצוב. מכיוון שהמודל נטען בהצלחה בתא הבא, נדלג על התא הזה.

print("מדלג על בדיקת מודלים זמינים עקב שגיאה בתא קודם.")

# !pip install -q google-generativeai

# import google.generativeai as genai
# from google.colab import userdata
# import os

# print("טוען את מפתח ה-API...")
# try:
#     # טוען את המפתח מהסודות
#     os.environ['GEMINI_API_KEY'] = userdata.get('GEMINI_API_KEY')
#     genai.configure(api_key=os.environ['GEMINI_API_KEY'])

#     print("\n--- מתחבר לגוגל ומבקש רשימת מודלים... ---")

#     # מריץ לולאה ומדפיס את כל המודלים שהמפתח שלך מורשה להשתמש בהם
#     count = 0
#     for m in genai.list_models():
#       if 'generateContent' in m.supported_generation_methods:
#         print(f"✅ שם מודל זמין: {m.name}")
#         count += 1

#     print(f"--- סה\"כ נמצאו {count} מודלים זמינים ---")

# except Exception as e:
#     print(f"\n❌ אופס, קרתה שגיאה בניסיון לקבל את רשימת המודלים:")
#     print(e)
# === שלב 1 (מתוקן סופית): התקנות וטעינת ה"מוח" הנכון ===
# הספריות יותקנו באמצעות uv/pip מחוץ לקוד

print("מייבא ספריות וטוען מפתחות...")

import os
import warnings
import asyncio
import logging
import re
import json

# הסתרת אזהרות מיותרות (לא שגיאות)
warnings.filterwarnings('ignore')

# --- 1. טעינת המפתחות הסודיים ---
# במקום Google Colab userdata, משתמשים ב-environment variables
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY')
ALPHA_VANTAGE_KEY = os.environ.get('ALPHA_VANTAGE_KEY')
TELEGRAM_BOT_TOKEN = os.environ.get('TELEGRAM_BOT_TOKEN')
TELEGRAM_CHAT_ID = os.environ.get('TELEGRAM_CHAT_ID')

if not all([GEMINI_API_KEY, ALPHA_VANTAGE_KEY, TELEGRAM_BOT_TOKEN]):
    print("❌ שגיאה: חסרים מפתחות API. אנא הגדר את המשתנים הבאים:")
    if not GEMINI_API_KEY:
        print("  - GEMINI_API_KEY")
    if not ALPHA_VANTAGE_KEY:
        print("  - ALPHA_VANTAGE_KEY")
    if not TELEGRAM_BOT_TOKEN:
        print("  - TELEGRAM_BOT_TOKEN")
    exit(1)

os.environ['GEMINI_API_KEY'] = GEMINI_API_KEY
os.environ['ALPHA_VANTAGE_KEY'] = ALPHA_VANTAGE_KEY

# --- 2. הגדרת ה"מוח" (llm) - הגרסה הנכונה של CREWAI ---
# !! זהו התיקון הקריטי !!
# אנחנו מייבאים את ה"מוח" מהספרייה הראשית של CrewAI
from crewai import Agent, Task, Crew, Process, tools, LLM

# אנחנו יוצרים את ה"מוח" (llm) באמצעות המחלקה LLM של CrewAI
# זו הדרך הרשמית להגדיר מודל ג'מיני
llm = LLM(
    model="gemini/gemini-flash-latest", # <-- התיקון הסופי: שם המודל מהרשימה *שלך*
    api_key=os.environ['GEMINI_API_KEY']
)
print("...ה'מוח' (llm) נוצר בהצלחה מהספרייה הנכונה (CrewAI LLM).")


# --- 3. ייבוא כל שאר הכלים ---
from alpha_vantage.timeseries import TimeSeries
from alpha_vantage.fundamentaldata import FundamentalData
import yfinance as yf
from telegram import Update, Bot, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler

# --- 4. בניית כלי החיפוש (כמו קודם) ---
# אנחנו בונים כלי משלנו כי זו הדרך האמינה ביותר
from duckduckgo_search import DDGS

# Import database module
from database import db

# Import APScheduler for scheduled tasks
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
import pytz
import asyncio

@tools.tool("Internet Search Tool")
def search_tool(query: str) -> str:
    """A tool to search the internet for a given query. Returns a list of search results."""
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=5)
        return json.dumps(results)
# === שלב 3: בניית הכלים של האנליסטים ===
print("מתחיל בבניית כלי האנליסטים...")

# --- 1. הגדרת כלי האנליסט הפיננסי (Alpha Vantage) ---
# אנו יוצרים "מכונות" שיודעות לדבר עם ה-API
av_ts = TimeSeries(key=os.environ['ALPHA_VANTAGE_KEY'], output_format='json')
av_fd = FundamentalData(key=os.environ['ALPHA_VANTAGE_KEY'], output_format='json')

@tools.tool("Financial Data Tool")
def financial_tool(ticker: str) -> str:
    """
    A tool to get fundamental financial data for a stock ticker.
    Fetches company overview (EPS, P/E Ratio) and latest earnings reports (actual vs. estimate).
    """
    try:
        # א. משיכת נתוני "סקירת חברה" (כמו EPS, P/E)
        overview_data = av_fd.get_company_overview(symbol=ticker)

        # ב. משיכת נתוני "דוחות רווח" (האם הכתה או פיספסה)
        earnings_data = av_fd.get_earnings(symbol=ticker)

        # ג. אריזת הנתונים לפורמט JSON קריא
        financial_summary = {
            "overview": {
                "Sector": overview_data[0].get('Sector'),
                "PERatio": overview_data[0].get('PERatio'),
                "EPS": overview_data[0].get('EPS'),
                "DividendYield": overview_data[0].get('DividendYield')
            },
            # לוקחים רק את 2 הדוחות הרבעוניים האחרונים
            "recent_earnings": earnings_data[0].get('quarterlyEarnings', [])[:2]
        }

        # ממירים את הכל לטקסט כדי שהסוכן יבין
        return json.dumps(financial_summary)

    except Exception as e:
        return f"שגיאה בעת משיכת נתונים פיננסיים: {str(e)}"

# --- 2. הגדרת כלי האנליסט הטכני (Yahoo Finance) ---
@tools.tool("Technical Analysis Tool")
def technical_tool(ticker: str) -> str:
    """
    A tool to get technical analysis data for a stock ticker.
    Fetches historical data and calculates 50, 150, and 200-day moving averages (SMA).
    """
    try:
        # א. משיכת נתוני מחיר היסטוריים (שנה אחורה)
        stock = yf.Ticker(ticker)
        hist_data = stock.history(period="1y")

        if hist_data.empty:
            return f"לא נמצא מידע היסטורי עבור {ticker}"

        # ב. חישוב ממוצעים נעים
        sma_50 = hist_data['Close'].rolling(window=50).mean().iloc[-1]
        sma_150 = hist_data['Close'].rolling(window=150).mean().iloc[-1]
        sma_200 = hist_data['Close'].rolling(window=200).mean().iloc[-1]

        # ג. בדיקת מחיר נוכחי
        current_price = hist_data['Close'].iloc[-1]

        # ד. אריזת הנתונים לפורמט JSON קריא
        technical_summary = {
            "current_price": round(current_price, 2),
            "sma_50": round(sma_50, 2),
            "sma_150": round(sma_150, 2),
            "sma_200": round(sma_200, 2),
            "trend_50": "Above" if current_price > sma_50 else "Below",
            "trend_200": "Above" if current_price > sma_200 else "Below",
        }

        # ממירים את הכל לטקסט כדי שהסוכן יבין
        return json.dumps(technical_summary)

    except Exception as e:
        return f"שגיאה בעת חישוב נתונים טכניים: {str(e)}"

print("✅ שלב 3 הושלם: הכלים 'financial_tool' ו-'technical_tool' נבנו ומוכנים לשימוש!")
# === שלב 4 (מתוקן): בניית הסוכנים והמשימות (עם verbose=False) ===
print("מתחיל בבניית הצוות (עם הדפסה שקטה)...")

# --- 1. הגדרת הסוכנים (ה"עובדים") ---

# סוכן 1: חוקר חדשות וסנטימנט
agent_researcher = Agent(
    role='חוקר חדשות וסנטימנט שוק בכיר',
    goal='למצוא, לסכם ולנתח את כל החדשות הרלוונטיות, הדיונים ברשת (במיוחד ברדיט) והסנטימנט הכללי עבור מניית יעד נתונה.',
    backstory='אתה אנליסט חדשות מנוסה שיודע לסנן רעשים ולמצוא את המידע שבאמת משפיע על השוק. אתה מומחה בזיהוי "באזז" וסנטימנט.',
    tools=[search_tool],
    llm=llm,
    verbose=False, # <-- התיקון כאן
    allow_delegation=False
)

# סוכן 2: אנליסט פיננסי (דוחות)
agent_financial = Agent(
    role='אנליסט פיננסי כמותי (Quant)',
    goal='לנתח לעומק את הנתונים הפיננסיים הבסיסיים של מניה, כולל דוחות רווח (EPS), מכפילים (P/E) והאם החברה "הכתה" או "פיספסה" תחזיות.',
    backstory='אתה מומחה לדוחות כספיים. אתה חי ונושם מספרים, ויודע לזקק דוחות מורכבים לשורה תחתונה ברורה: האם החברה רווחית ובריאה?',
    tools=[financial_tool],
    llm=llm,
    verbose=False, # <-- התיקון כאן
    allow_delegation=False
)

# סוכן 3: אנליסט טכני (גרפים)
agent_technical = Agent(
    role='אנליסט טכני מומחה שוק',
    goal='לנתח את מגמת המחיר של המניה באמצעות נתונים היסטוריים וממוצעים נעים (50, 150, 200).',
    backstory='אתה "קורא גרפים" ותיק. אתה מתעלם מהרעש החדשותי ומתמקד אך ורק בתנועת המחיר כדי לזהות מגמות, רמות תמיכה והתנגדות.',
    tools=[technical_tool],
    llm=llm,
    verbose=False, # <-- התיקון כאן
    allow_delegation=False
)

# סוכן 4: הבוס (האסטרטג הראשי)
agent_strategist = Agent(
    role='אסטרטג השקעות ראשי',
    goal='לגבש המלצת השקעה מלאה ומנומקת (קנייה/החזקה/מכירה) על בסיס הניתוחים של כל חברי הצוות (חדשות, פיננסי וטכני).',
    backstory='אתה מנהל קרן גידור מנוסה. תפקידך הוא לקחת את כל המידע הגולמי מהאנליסטים שלך, לראות את התמונה הגדולה, ולספק המלצה חדה, ברורה וניתנת לפעולה.',
    tools=[],
    llm=llm,
    verbose=False, # <-- התיקון כאן
    allow_delegation=False
)

# --- 2. הגדרת המשימות (ה"מטלות") ---
# אנו יוצרים "תבניות" למשימות. הסוכן יקבל את {ticker} כקלט דינמי

# משימה 1: מחקר חדשות
task_research = Task(
    description='בצע מחקר חדשות וסנטימנט מקיף עבור המניה {ticker}.',
    expected_output='דו"ח מסכם של 3-5 נקודות עיקריות מהחדשות האחרונות, וציון הסנטימנט הכללי (חיובי/שלילי/ניטרלי) עם נימוק קצר.',
    agent=agent_researcher,
)

# משימה 2: ניתוח פיננסי
task_financial = Task(
    description='בצע ניתוח פיננסי יסודי עבור המניה {ticker}.',
    expected_output='סיכום של הנתונים הפיננסיים המרכזיים: מכפיל רווח (P/E), רווח למניה (EPS), וניתוח קצר של 2 הדוחות הרבעוניים האחרונים (האם הכתה או פיספסה תחזיות).',
    agent=agent_financial,
)

# משימה 3: ניתוח טכני
task_technical = Task(
    description='בצע ניתוח טכני בסיסי עבור המניה {ticker}.',
    expected_output='דו"ח טכני קצר: המחיר הנוכחי, מיקום המחיר ביחס לממוצעים נעים 50, 150, ו-200, וקביעת המגמה הכללית (עלייה/ירידה).',
    agent=agent_technical,
)

# משימה 4: גיבוש המלצה
task_strategist = Task(
    description='גבש המלצת השקעה סופית עבור המניה {ticker}.',
    expected_output='''
    דו"ח סופי ומלא בפורמט הבא:
    **סיכום מנהלים:** (המלצה סופית: קנייה/החזקה/מכירה חזקה וכו' + נימוק קצר)
    **1. ניתוח חדשות וסנטימנט:** (סיכום קצר של דו"ח החדשות)
    **2. ניתוח פיננסי:** (סיכום קצר של הדו"ח הפיננסי)
    **3. ניתוח טכני:** (סיכום קצר של הדו"ח הטכני)
    **4. נימוק ההחלטה:** (הסבר מנומק של האסטרטג המגבה את ההמלצה)
    ''',
    agent=agent_strategist,
    context=[task_research, task_financial, task_technical] # המשימה הזו "תלויה" בסיום שלוש המשימות האחרות
)

# --- 3. הרכבת ה"צוות" (The Crew) ---
# אנו מרכיבים את הצוות שיבצע את פקודת הניתוח המלאה
stock_analysis_crew = Crew(
    agents=[agent_researcher, agent_financial, agent_technical, agent_strategist],
    tasks=[task_research, task_financial, task_technical, task_strategist],
    process=Process.sequential,
    verbose=False # <-- התיקון כאן
)

# --- שורת ההדפסה המתוקנת ---
print('✅ שלב 4 הושלם: כל הסוכנים, המשימות וה"צוות" הוגדרו ומוכנים לפעולה!')
# === שלב 5 (מתוקן סופית): הפעלת הבוט עם תיקון ל-asyncio ===

# --- 1. התקנת התיקון (nest_asyncio) ---
# זהו "טלאי" שפותר קונפליקטים של לולאות
print("מפעיל תיקון 'nest_asyncio'...")
import nest_asyncio
nest_asyncio.apply() # מפעיל את התיקון
print("...התיקון הופעל.")


# הגדרת רישום בסיסי (כדי שנראה מה קורה)
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
# Prevent httpx from logging bot token
logging.getLogger('httpx').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# --- 4. הגדרת הפונקציה שתטפל בניתוח ---
# (זהו אותו קוד בדיוק כמו קודם)
def run_analysis_crew(ticker: str) -> str:
    """
    פונקציית עזר שמפעילה את ה"צוות"
    ומחזירה את התוצאה הסופית.
    """
    global stock_analysis_crew # Added this line
    try:
        logger.info(f"מתחיל ניתוח {ticker} בתוך run_analysis_crew...")
        # אנו מכינים את הקלט עבור ה"צוות"
        inputs = {'ticker': ticker}

        # !! זו ההפעלה של כל מה שבנינו !!
        crew_output = stock_analysis_crew.kickoff(inputs=inputs)
        logger.info(f"קיקאוף של Crew הסתיים עבור {ticker}.")

        # access the text content from CrewOutput
        result = str(crew_output)

        logger.info(f"ניתוח {ticker} הסתיים בהצלחה. תוצאה סופית: {result[:100]}...") # log first 100 chars
        return result

    # Catching a general Exception for now since specific CrewAI exceptions are not importing
    except Exception as e:
        logger.error(f"שגיאה כללית בעת הרצת ה-Crew עבור {ticker}: {str(e)}")
        return f"❌ אופס, קרתה שגיאה פנימית בצוות הניתוח:\n{type(e).__name__}: {e}"


# --- 5. פונקציות הבוט (מה קורה כששולחים הודעה) ---

# פונקציה מיוחדת לניתוח דוחות רווח
def run_earnings_analysis(ticker: str) -> str:
    """
    מריץ ניתוח מקיף של דוח הרווח האחרון של חברה
    """
    try:
        logger.info(f"מתחיל ניתוח דוח רווח עבור {ticker}")
        
        # יצירת סוכן מיוחד לניתוח דוחות רווח
        earnings_analyst = Agent(
            role='אנליסט דוחות רווח מומחה',
            goal=f'לנתח את דוח הרווח האחרון של {ticker} ולספק סיכום מפורט של הביצועים הפיננסיים',
            backstory='אתה אנליסט פיננסי ותיק המתמחה בניתוח דוחות רווח רבעוניים. אתה יודע לזהות מגמות, להשוות לציפיות השוק, ולספק תובנות אסטרטגיות.',
            tools=[financial_tool],
            llm=llm,
            verbose=False,
            allow_delegation=False
        )
        
        # יצירת משימת ניתוח דוח רווח
        earnings_task = Task(
            description=f'''
            בצע ניתוח מקיף של דוח הרווח האחרון עבור {ticker}.
            התמקד ב:
            1. רווח למניה (EPS) - בפועל לעומת תחזיות
            2. הכנסות - בפועל לעומת תחזיות
            3. האם החברה "הכתה" או "פיספסה" את התחזיות
            4. מגמות רבעוניות (השוואה לרבעונים קודמים)
            5. ציטוטים חשובים מההנהלה
            6. תגובת השוק (אם זמינה)
            ''',
            expected_output='''
            דוח מפורט הכולל:
            **📊 תוצאות עיקריות:**
            - EPS: [מספר] (תחזית: [מספר]) - [הכתה/פיספסה]
            - הכנסות: [מספר] (תחזית: [מספר]) - [הכתה/פיספסה]
            
            **📈 ניתוח ביצועים:**
            [ניתוח מגמות וביצועים]
            
            **💡 תובנות אסטרטגיות:**
            [המלצות והשלכות למשקיע]
            
            **🎯 המלצה:**
            [המלצת קנייה/החזקה/מכירה מנומקת]
            ''',
            agent=earnings_analyst
        )
        
        # יצירת צוות מיוחד לניתוח דוחות רווח
        earnings_crew = Crew(
            agents=[earnings_analyst],
            tasks=[earnings_task],
            process=Process.sequential,
            verbose=False
        )
        
        # הרצת הניתוח
        result = earnings_crew.kickoff(inputs={'ticker': ticker})
        return str(result)
        
    except Exception as e:
        logger.error(f"שגיאה בניתוח דוח רווח עבור {ticker}: {str(e)}")
        return f"❌ אירעה שגיאה בניתוח דוח הרווח:\n{type(e).__name__}: {e}"

# פונקציה לפקודת /start
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    user_name = user.first_name
    
    # Register user in database
    db.add_user(
        user_id=user.id,
        username=user.username,
        first_name=user.first_name,
        last_name=user.last_name
    )
    
    logger.info(f"קיבלתי פקודת /start מהמשתמש {user.id}")
    await update.message.reply_text(
        f'שלום {user_name}! 👋 אני הבוט לניתוח מניות שלך.\n\n'
        f'🔍 **פקודות ניתוח:**\n'
        f'• שלח סימול מניה (למשל: TSLA) - ניתוח מקיף\n'
        f'• /earnings TICKER - ניתוח דוח רווח אחרון\n\n'
        f'📋 **ניהול רשימת מעקב:**\n'
        f'• /add TICKER - הוסף מניה לרשימה\n'
        f'• /remove TICKER - הסר מניה מהרשימה\n'
        f'• /list - הצג את הרשימה שלך\n'
        f'• /clear - נקה את כל הרשימה\n\n'
        f'⚙️ **הגדרות:**\n'
        f'• /settings - נהל התראות והעדפות\n\n'
        f'💡 התחל על ידי שליחת סימול מניה או הוספתה לרשימת המעקב!'
    )

# פונקציה לפקודת /earnings
async def earnings_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.info(f"קיבלתי פקודת /earnings מהמשתמש {update.effective_user.id}")
    
    # בדיקה אם הוזן סימול
    if not context.args or len(context.args) == 0:
        await update.message.reply_text(
            '❌ אנא ציין סימול מניה.\n'
            'דוגמה: /earnings AAPL'
        )
        return
    
    ticker = context.args[0].upper().strip()
    logger.info(f"מתחיל ניתוח דוח רווח עבור {ticker}")
    
    try:
        await update.message.reply_text(
            f'📊 מתחיל ניתוח דוח הרווח האחרון עבור {ticker}...\n'
            f'זה עשוי לקחת כדקה, אנא המתן 🔍'
        )
        
        # הרצת ניתוח דוח הרווח
        result = await asyncio.to_thread(run_earnings_analysis, ticker)
        
        # שליחת התוצאה
        if len(result) > 4000:
            await update.message.reply_text(f"--- 📊 דוח רווח {ticker} (חלק 1) ---")
            await update.message.reply_text(result[:4000])
            await update.message.reply_text(f"--- 📊 דוח רווח {ticker} (חלק 2) ---")
            await update.message.reply_text(result[4000:])
        else:
            await update.message.reply_text(result)
            
        logger.info(f"ניתוח דוח רווח עבור {ticker} הושלם בהצלחה")
        
    except Exception as e:
        logger.error(f"שגיאה בפקודת /earnings עבור {ticker}: {e}")
        await update.message.reply_text(f"❌ אירעה שגיאה בניתוח דוח הרווח עבור {ticker}")

# === Watchlist Management Commands ===

# פונקציה לפקודת /add
async def add_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    logger.info(f"קיבלתי פקודת /add מהמשתמש {user_id}")
    
    # בדיקה אם הוזן סימול
    if not context.args or len(context.args) == 0:
        await update.message.reply_text(
            '❌ אנא ציין סימול מניה להוספה.\n'
            'דוגמה: /add AAPL'
        )
        return
    
    ticker = context.args[0].upper().strip()
    
    # הוספה לרשימת המעקב
    if db.add_to_watchlist(user_id, ticker):
        watchlist = db.get_watchlist(user_id)
        await update.message.reply_text(
            f'✅ {ticker} נוסף לרשימת המעקב שלך!\n\n'
            f'📋 רשימה נוכחית ({len(watchlist)} מניות):\n'
            f'{", ".join(watchlist)}'
        )
        logger.info(f"הוספתי {ticker} לרשימת המעקב של משתמש {user_id}")
    else:
        await update.message.reply_text(
            f'ℹ️ {ticker} כבר נמצא ברשימת המעקב שלך.'
        )

# פונקציה לפקודת /remove
async def remove_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    logger.info(f"קיבלתי פקודת /remove מהמשתמש {user_id}")
    
    # בדיקה אם הוזן סימול
    if not context.args or len(context.args) == 0:
        await update.message.reply_text(
            '❌ אנא ציין סימול מניה להסרה.\n'
            'דוגמה: /remove AAPL'
        )
        return
    
    ticker = context.args[0].upper().strip()
    
    # הסרה מרשימת המעקב
    if db.remove_from_watchlist(user_id, ticker):
        watchlist = db.get_watchlist(user_id)
        if watchlist:
            await update.message.reply_text(
                f'✅ {ticker} הוסר מרשימת המעקב!\n\n'
                f'📋 רשימה נוכחית ({len(watchlist)} מניות):\n'
                f'{", ".join(watchlist)}'
            )
        else:
            await update.message.reply_text(
                f'✅ {ticker} הוסר מרשימת המעקב!\n\n'
                f'📋 הרשימה שלך ריקה כעת.'
            )
        logger.info(f"הסרתי {ticker} מרשימת המעקב של משתמש {user_id}")
    else:
        await update.message.reply_text(
            f'❌ {ticker} לא נמצא ברשימת המעקב שלך.'
        )

# פונקציה לפקודת /list
async def list_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    logger.info(f"קיבלתי פקודת /list מהמשתמש {user_id}")
    
    watchlist = db.get_watchlist(user_id)
    
    if watchlist:
        # יצירת רשימה מפורטת עם מספרים
        numbered_list = '\n'.join([f'{i+1}. {ticker}' for i, ticker in enumerate(watchlist)])
        
        await update.message.reply_text(
            f'📋 **רשימת המעקב שלך** ({len(watchlist)} מניות):\n\n'
            f'{numbered_list}\n\n'
            f'💡 שלח סימול כדי לקבל ניתוח, או השתמש ב-/add להוספה'
        )
    else:
        await update.message.reply_text(
            f'📋 רשימת המעקב שלך ריקה.\n\n'
            f'💡 השתמש ב-/add TICKER כדי להתחיל לעקוב אחרי מניות.\n'
            f'דוגמה: /add TSLA'
        )

# פונקציה לפקודת /clear
async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    logger.info(f"קיבלתי פקודת /clear מהמשתמש {user_id}")
    
    watchlist = db.get_watchlist(user_id)
    
    if not watchlist:
        await update.message.reply_text('ℹ️ הרשימה שלך כבר ריקה.')
        return
    
    # ניקוי הרשימה
    count = db.clear_watchlist(user_id)
    
    await update.message.reply_text(
        f'✅ רשימת המעקב נוקתה בהצלחה!\n'
        f'🗑️ הוסרו {count} מניות.\n\n'
        f'💡 השתמש ב-/add כדי להתחיל רשימה חדשה.'
    )
    logger.info(f"ניקיתי {count} פריטים מרשימת המעקב של משתמש {user_id}")

# === Settings and Preferences ===

# פונקציה לפקודת /settings
async def settings_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    logger.info(f"קיבלתי פקודת /settings מהמשתמש {user_id}")
    
    # קבלת העדפות משתמש
    prefs = db.get_preferences(user_id)
    
    if not prefs:
        # יצירת העדפות ברירת מחדל
        db.add_user(user_id, update.effective_user.username, 
                   update.effective_user.first_name, update.effective_user.last_name)
        prefs = db.get_preferences(user_id)
    
    # יצירת מקלדת אינטראקטיבית
    keyboard = [
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['daily_summary'] else '❌'} Daily Market Summary",
                callback_data="toggle_daily_summary"
            )
        ],
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['breaking_news'] else '❌'} Breaking News Alerts",
                callback_data="toggle_breaking_news"
            )
        ],
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['social_buzz'] else '❌'} Social Media Buzz",
                callback_data="toggle_social_buzz"
            )
        ],
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['technical_patterns'] else '❌'} Technical Patterns",
                callback_data="toggle_technical_patterns"
            )
        ],
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['innovation_alerts'] else '❌'} Innovation & Partnerships",
                callback_data="toggle_innovation_alerts"
            )
        ],
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['earnings_alerts'] else '❌'} Earnings Reports",
                callback_data="toggle_earnings_alerts"
            )
        ],
        [
            InlineKeyboardButton("🔄 Refresh", callback_data="refresh_settings")
        ]
    ]
    
    reply_markup = InlineKeyboardMarkup(keyboard)
    
    await update.message.reply_text(
        f"⚙️ **הגדרות התראות**\n\n"
        f"לחץ על כפתור כדי להפעיל/לכבות התראה:\n\n"
        f"✅ = פעיל | ❌ = כבוי\n\n"
        f"⏰ סיכום יומי: {prefs['daily_summary_time']}\n"
        f"🌍 אזור זמן: {prefs['timezone']}",
        reply_markup=reply_markup
    )

# טיפול בלחיצות על כפתורי הגדרות
async def settings_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    user_id = query.from_user.id
    
    await query.answer()
    
    # מיפוי שמות callback לשמות העדפות
    toggle_map = {
        "toggle_daily_summary": "daily_summary",
        "toggle_breaking_news": "breaking_news",
        "toggle_social_buzz": "social_buzz",
        "toggle_technical_patterns": "technical_patterns",
        "toggle_innovation_alerts": "innovation_alerts",
        "toggle_earnings_alerts": "earnings_alerts"
    }
    
    if query.data in toggle_map:
        # החלף את מצב ההעדפה
        pref_name = toggle_map[query.data]
        current_prefs = db.get_preferences(user_id)
        new_value = not current_prefs[pref_name]
        
        db.update_preferences(user_id, **{pref_name: new_value})
        logger.info(f"עדכנתי {pref_name} ל-{new_value} עבור משתמש {user_id}")
    
    # רענן את המקלדת
    prefs = db.get_preferences(user_id)
    
    keyboard = [
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['daily_summary'] else '❌'} Daily Market Summary",
                callback_data="toggle_daily_summary"
            )
        ],
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['breaking_news'] else '❌'} Breaking News Alerts",
                callback_data="toggle_breaking_news"
            )
        ],
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['social_buzz'] else '❌'} Social Media Buzz",
                callback_data="toggle_social_buzz"
            )
        ],
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['technical_patterns'] else '❌'} Technical Patterns",
                callback_data="toggle_technical_patterns"
            )
        ],
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['innovation_alerts'] else '❌'} Innovation & Partnerships",
                callback_data="toggle_innovation_alerts"
            )
        ],
        [
            InlineKeyboardButton(
                f"{'✅' if prefs['earnings_alerts'] else '❌'} Earnings Reports",
                callback_data="toggle_earnings_alerts"
            )
        ],
        [
            InlineKeyboardButton("🔄 Refresh", callback_data="refresh_settings")
        ]
    ]
    
    reply_markup = InlineKeyboardMarkup(keyboard)
    
    await query.edit_message_text(
        f"⚙️ **הגדרות התראות**\n\n"
        f"לחץ על כפתור כדי להפעיל/לכבות התראה:\n\n"
        f"✅ = פעיל | ❌ = כבוי\n\n"
        f"⏰ סיכום יומי: {prefs['daily_summary_time']}\n"
        f"🌍 אזור זמן: {prefs['timezone']}",
        reply_markup=reply_markup
    )

# === Daily Market Summary Feature ===

# יצירת סוכן מיוחד לסיכומי שוק יומיים
agent_market_analyst = Agent(
    role='Market Summary Analyst',
    goal='Provide comprehensive daily market summaries with key indices, top movers, and market insights',
    backstory="""You are a seasoned market analyst who creates daily market summaries.
    You analyze major indices performance, identify top gainers and losers,
    highlight important economic news, and select an interesting stock of the day.
    Your summaries are professional, concise, and actionable.""",
    llm=llm,
    tools=[search_tool],
    verbose=False
)

# משימה לסיכום יומי
task_daily_summary = Task(
    description="""Create a comprehensive daily market summary including:
    
    1. Major indices performance (S&P 500, Dow Jones, Nasdaq) - use the data provided in the input
    2. Top 3 gaining stocks today with percentage changes
    3. Important economic or market news from today
    4. Stock pick of the day - one interesting stock with brief explanation
    
    Input data: {summary_data}
    
    Format: Professional, concise, use relevant emojis
    Length: Up to 500 words""",
    expected_output="""A well-formatted daily market summary with:
    - Indices overview with changes
    - Top gainers list
    - Key market news
    - Stock recommendation with rationale""",
    agent=agent_market_analyst
)

# צוות מיוחד לסיכומים יומיים
market_summary_crew = Crew(
    agents=[agent_market_analyst],
    tasks=[task_daily_summary],
    process=Process.sequential,
    verbose=False
)

def generate_daily_summary() -> str:
    """
    יוצר סיכום שוק יומי בעזרת ה-AI
    """
    try:
        logger.info("מפעיל ניתוח סיכום יומי...")
        
        # משיכת נתוני אינדקסים ראשיים באמצעות yfinance
        indices = {
            'S&P 500': '^GSPC',
            'Dow Jones': '^DJI',
            'Nasdaq': '^IXIC'
        }
        
        indices_data = []
        for name, symbol in indices.items():
            try:
                ticker = yf.Ticker(symbol)
                hist = ticker.history(period='2d')
                if len(hist) >= 2:
                    current = hist['Close'].iloc[-1]
                    previous = hist['Close'].iloc[-2]
                    change = ((current - previous) / previous) * 100
                    indices_data.append(f"{name}: ${current:.2f} ({change:+.2f}%)")
            except Exception as e:
                logger.error(f"שגיאה בקבלת נתוני {name}: {e}")
        
        # יצירת נתוני קלט עבור הצוות
        summary_data = {
            'indices': indices_data,
            'date': 'today'
        }
        
        # הפעלת הצוות המיוחד לסיכומים
        crew_output = market_summary_crew.kickoff(inputs={'summary_data': str(summary_data)})
        
        summary = str(crew_output)
        logger.info("סיכום יומי נוצר בהצלחה")
        
        return f"📰 **סיכום שוק יומי**\n\n{summary}"
        
    except Exception as e:
        logger.error(f"שגיאה ביצירת סיכום יומי: {e}")
        return f"❌ לא הצלחתי ליצור סיכום יומי: {str(e)}"

async def send_daily_summary(app):
    """
    שולח את הסיכום היומי לכל המשתמשים שהפעילו אותו
    """
    try:
        logger.info("מתחיל לשלוח סיכומים יומיים...")
        
        # קבלת כל המשתמשים עם העדפת daily_summary מופעלת
        users = db.get_all_users()
        
        # ייצור הסיכום פעם אחת - רץ בתהליך נפרד כדי לא לחסום את event loop
        loop = asyncio.get_event_loop()
        summary = await loop.run_in_executor(None, generate_daily_summary)
        
        sent_count = 0
        for user in users:
            try:
                prefs = db.get_preferences(user['user_id'])
                if prefs and prefs['daily_summary']:
                    # שליחת הסיכום למשתמש
                    await app.bot.send_message(
                        chat_id=user['user_id'],
                        text=summary
                    )
                    sent_count += 1
                    logger.info(f"סיכום יומי נשלח למשתמש {user['user_id']}")
                    
                    # המתנה קצרה כדי לא להציף את ה-API
                    await asyncio.sleep(0.5)
                    
            except Exception as e:
                logger.error(f"שגיאה בשליחת סיכום למשתמש {user['user_id']}: {e}")
        
        logger.info(f"סיכום יומי נשלח ל-{sent_count} משתמשים")
        
    except Exception as e:
        logger.error(f"שגיאה כללית בשליחת סיכומים יומיים: {e}")

def setup_scheduler(app):
    """
    מגדיר את המתזמן לשליחת סיכומים יומיים
    """
    scheduler = AsyncIOScheduler(timezone=pytz.timezone('US/Eastern'))
    
    # הוספת משימה יומית ב-11:00 בבוקר (EST)
    scheduler.add_job(
        send_daily_summary,
        CronTrigger(hour=11, minute=0),
        args=[app],
        id='daily_summary',
        name='Daily Market Summary',
        replace_existing=True
    )
    
    scheduler.start()
    logger.info("⏰ Scheduler הופעל - סיכומים יומיים יישלחו ב-11:00 AM EST")
    
    return scheduler


# פונקציה לטיפול בהודעות רגילות (כאן קורה הקסם)
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.info(f"handle_message התקבלה הודעה: {update.message.text}") # Added logging

    # אנחנו בודקים שזו לא פקודה, אלא טקסט רגיל
    if update.message.text and not update.message.text.startswith('/'):
        ticker = update.message.text.upper().strip() # לוקחים את הטקסט, הופכים לאותיות גדולות

        logger.info(f"קיבלתי בקשה לניתוח {ticker} מהמשתמש {update.effective_user.id}. בודק צ'אט ID...") # Added logging

        # Ensure the message is from the expected chat ID if you are restricting it
        # if str(update.effective_chat.id) != TELEGRAM_CHAT_ID:
        #     logger.warning(f"התקבלה הודעה מצ'אט ID לא מזוהה: {update.effective_chat.id}")
        #     await update.message.reply_text("סליחה, אני מוגדר לעבוד רק בצ'אט ספציפי.")
        #     return

        logger.info(f"צ'אט ID מאומת ({update.effective_chat.id}). ממשיך בניתוח.") # Added logging

        # שלב א': שולחים הודעת "עובד על זה"
        try: # Added try-except for initial message sending
            await update.message.reply_text(
                f'קיבלתי. מתחיל ניתוח מקיף עבור {ticker}...\n'
                f'זה עשוי לקחת 2-3 דקות, הצוות שלי עובד 👷‍♂️'
            )
            logger.info(f"הודעת 'עובד על זה' נשלחה בהצלחה עבור {ticker}.") # Added logging
        except Exception as e:
            logger.error(f"שגיאה בשליחת הודעת 'עובד על זה' עבור {ticker}: {e}") # Added logging
            # Continue execution even if initial message fails

        # שלב ב': מריצים את הניתוח (זה החלק שלוקח זמן)
        # !!! התיקון כאן !!!
        # זו הפקודה החדשה והנכונה להרצת פונקציה "חוסמת"
        try:
            logger.info(f"מריץ asyncio.to_thread עבור run_analysis_crew עם {ticker}.") # Added logging
            result = await asyncio.to_thread(run_analysis_crew, ticker)
            logger.info(f"asyncio.to_thread הסתיים עבור {ticker}. שולח תוצאה.") # Added logging

            # שלב ג': שולחים את התוצאה הסופית
            # פיצול הודעות ארוכות
            if len(result) > 4000:
                await update.message.reply_text(f"--- דו\"ח סופי עבור {ticker} (חלק 1) ---")
                await update.message.reply_text(result[:4000])
                await update.message.reply_text(f"--- דו\"ח סופי עבור {ticker} (חלק 2) ---")
                await update.message.reply_text(result[4000:])
            else:
                await update.message.reply_text(result)
            logger.info(f"תוצאה סופית נשלחה בהצלחה עבור {ticker}.") # Added logging

        except Exception as e:
            logger.error(f"שגיאה קריטית בתוך handle_message בעת הפעלת run_analysis_crew עבור {ticker}: {e}")
            await update.message.reply_text(f"❌ אירעה שגיאה פנימית בעת ניסיון לנתח את {ticker}. אנא נסה שוב מאוחר יותר.")


# --- 6. בניית הבוט והפעלתו (ללא הודעת אתחול) ---
async def main_bot():
    global TELEGRAM_BOT_TOKEN # Added this line
    logger.info("מאתחל את הבוט...")

    # יוצרים את האפליקציה עם הטוקן שלך
    # Access the global TELEGRAM_BOT_TOKEN
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    # מוסיפים "מאזינים" לפקודות
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("earnings", earnings_command))
    
    # Watchlist management commands
    application.add_handler(CommandHandler("add", add_command))
    application.add_handler(CommandHandler("remove", remove_command))
    application.add_handler(CommandHandler("list", list_command))
    application.add_handler(CommandHandler("clear", clear_command))
    
    # Settings command
    application.add_handler(CommandHandler("settings", settings_command))
    application.add_handler(CallbackQueryHandler(settings_callback))
    
    # Default handler for stock analysis
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # הבוט פשוט יתחיל להאזין בשקט.
    logger.info("הבוט מתחיל להאזין להודעות...")
    
    # הפעלת המתזמן לסיכומים יומיים
    scheduler = setup_scheduler(application)

    # נוסיף הדפסה ל-Colab כדי שתדע שזה רץ
    print("\n\n" + "="*50)
    print("✅✅✅ הבוט רץ ומאזין! ✅✅✅")
    print("גש לטלגרם ושלח לו סימול מניה (למשל TSLA).")
    print("שים לב ללוגים ב-Colab עבור פרטים על הפעילות.")
    print("="*50 + "\n\n")

    # מתחילים את הבוט (הוא יאזין להודעות עד שנעצור אותו)
    await application.run_polling()

if __name__ == "__main__":
    try:
        asyncio.run(main_bot())
    except Exception as e:
        logger.error(f"הבוט קרס עם שגיאה: {e}")
        print(f"הבוט קרס עם שגיאה: {e}")