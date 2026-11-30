import os
import time
import feedparser
import trafilatura
import requests
from google import genai

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

RSS_FEEDS = {
    "BBC": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "Al Jazeera": "https://www.aljazeera.com/xml/rss/all.xml",
    "France 24": "https://www.france24.com/en/rss",
}

MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY)
HISTORY_FILE = "sent_urls.txt"


def load_sent_urls():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return []


def save_sent_urls(urls):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        for url in urls[-500:]:
            f.write(url + "\n")


def send_telegram_message(text):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": TELEGRAM_CHAT_ID, "text": text[:4000]},
        timeout=30,
    )
    if resp.status_code != 200:
        print("Telegram error:", resp.text)
        return False
    return True


def analyze_and_summarize(source_name, title, article_text):
    prompt = f"""
تۆۋەندىكى {source_name} خەۋىرىنى ئوقۇپ چىقىپ، توغرا ۋە راۋان ئەدەبىي ئۇيغۇر تىلىدا تۆۋەندىكى قېلىپ بويىچە تەييارلاپ بەر:

📰 ماۋزۇ: (ماۋزۇنى ئۇيغۇرچىغا تەرجىمە قىل)
📌 قىسقىچە مەزمۇنى: (خەۋەردىكى ئەڭ مۇھىم 3 نۇقتىنى قىسقا قىلىپ يىغىنچاقلا)
🔍 تەھلىل: (بۇ ۋەقەنىڭ سەۋەبى ياكى تەسىرى ھەققىدە 1-2 جۈملە ئوبيېكتىپ تەھلىل ياز)

ئەسلى ماۋزۇ: {title}
خەۋەر تېكىستى:
{article_text[:8000]}
"""
    last_error = None
    for model_name in MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            if response.text:
                return response.text
        except Exception as e:
            print(f"Model {model_name} failed: {e}")
            last_error = e
            time.sleep(2)
    raise last_error


def main():
    sent_urls = load_sent_urls()
    sent_set = set(sent_urls)

    for source_name, rss_url in RSS_FEEDS.items():
        print(f"Checking {source_name}...")
        feed = feedparser.parse(rss_url)
        for entry in feed.entries[:2]:
            link = entry.get("link")
            if not link or link in sent_set:
                continue

            downloaded = trafilatura.fetch_url(link)
            article_text = trafilatura.extract(downloaded) if downloaded else None
            if not article_text:
                article_text = entry.get("summary", entry.get("title", ""))

            try:
                result = analyze_and_summarize(source_name, entry.get("title", ""), article_text)
                msg = f"{result}\n\n🔗 مەنبە ({source_name}): {link}"
                if send_telegram_message(msg):
                    sent_urls.append(link)
                    sent_set.add(link)
                time.sleep(4)
            except Exception as e:
                print(f"Error processing {link}: {e}")

    save_sent_urls(sent_urls)


if __name__ == "__main__":
    main()
