import os
import re
import time
import subprocess
import feedparser
import trafilatura
import requests
import numpy as np
import scipy.io.wavfile
import torch
import uroman as ur
from transformers import VitsModel, AutoTokenizer
from google import genai

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

RSS_FEEDS = {
    "خىتاي ھەربىي تەرەققىياتى": "https://news.google.com/rss/search?q=(%22PLA%22+OR+%22Chinese+military%22+OR+%22China+military%22)+AND+(modernization+OR+weapon+OR+missile+OR+aircraft+OR+carrier+OR+navy+OR+drill+OR+drone+OR+stealth+OR+hypersonic)+when:2d&hl=en-US&gl=US&ceid=US:en",
    "خىتاي سىياسەت-ئىقتىساد": "https://news.google.com/rss/search?q=(China+OR+Beijing+OR+%22Xi+Jinping%22)+AND+(diplomacy+OR+economy+OR+trade+OR+sanctions+OR+tariffs+OR+policy+OR+summit+OR+defense)+when:2d&hl=en-US&gl=US&ceid=US:en",
    "SCMP China": "https://www.scmp.com/rss/4/feed",
    "The War Zone": "https://www.twz.com/feed",
    "USNI News": "https://news.usni.org/feed",
}

CHINA_KEYWORDS = ["china", "chinese", "pla", "plan", "plaaf", "beijing", "prc", "xi jinping"]
TOPIC_KEYWORDS = [
    "military", "pla", "plaaf", "army", "navy", "air force", "rocket force",
    "weapon", "missile", "hypersonic", "nuclear", "aircraft carrier", "fujian",
    "destroyer", "submarine", "warship", "fighter", "stealth", "j-20", "j-35", "j-36",
    "bomber", "drone", "uav", "satellite", "drill", "exercise", "defense", "defence",
    "policy", "diplomacy", "diplomatic", "foreign", "summit", "treaty", "alliance",
    "economy", "economic", "trade", "tariff", "sanction", "export", "import",
    "gdp", "yuan", "pboc", "semiconductor", "chip", "technology", "ai", "manufacturing",
    "xi jinping", "politburo", "ministry", "taiwan", "south china sea", "russia", "us", "eu"
]

MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY)
HISTORY_FILE = "sent_urls.txt"

tts_model = None
tts_tokenizer = None
uroman_conv = None


def load_tts():
    global tts_model, tts_tokenizer, uroman_conv
    if tts_model is None:
        print("Loading Uyghur TTS model...")
        tts_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-uig")
        tts_model = VitsModel.from_pretrained("facebook/mms-tts-uig")
        uroman_conv = ur.Uroman()


def clean_text_for_tts(text):
    text = re.sub(r"https?://\S+", "", text)
    text = text.replace("\n", ". ")
    text = re.sub(r"[^\u0600-\u06FFa-zA-Z0-9\s.,،؛!؟\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:900]


def send_telegram_voice(text):
    try:
        clean_text = clean_text_for_tts(text)
        if len(clean_text) < 10:
            return

        load_tts()
        roman_text = uroman_conv.romanize_string(clean_text, lcode="uig")
        if not roman_text.strip():
            return

        inputs = tts_tokenizer(roman_text, return_tensors="pt")
        with torch.no_grad():
            output = tts_model(**inputs).waveform

        waveform = output.squeeze().cpu().numpy()
        waveform_int16 = np.int16(np.clip(waveform, -1.0, 1.0) * 32767)
        scipy.io.wavfile.write("voice.wav", rate=tts_model.config.sampling_rate, data=waveform_int16)

        ogg_ok = subprocess.run(
            ["ffmpeg", "-y", "-i", "voice.wav", "-c:a", "libopus", "-b:a", "32k", "voice.ogg"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0

        if ogg_ok and os.path.exists("voice.ogg"):
            with open("voice.ogg", "rb") as f:
                requests.post(
                    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendVoice",
                    data={"chat_id": TELEGRAM_CHAT_ID},
                    files={"voice": f},
                    timeout=60,
                )
        else:
            with open("voice.wav", "rb") as f:
                requests.post(
                    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendAudio",
                    data={"chat_id": TELEGRAM_CHAT_ID, "title": "ئاۋازلىق خەۋەر"},
                    files={"audio": f},
                    timeout=60,
                )
    except Exception as e:
        print(f"TTS error: {e}")


def load_sent_urls():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return []


def save_sent_urls(urls):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        for url in urls[-500:]:
            f.write(url + "\n")


def is_china_relevant(source_name, title, summary):
    text = f"{title} {summary}".lower()
    has_china = any(c in text for c in CHINA_KEYWORDS)
    if source_name == "SCMP China":
        has_china = True
    has_topic = any(t in text for t in TOPIC_KEYWORDS)
    return has_china and has_topic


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
سەن خىتاينىڭ ھەربىي ئىشلىرى، سىياسىتى، دىپلوماتىيەسى ۋە ئىقتىسادىنى كۆزىتىدىغان مۇتەخەسسىس تەھلىلچى.

تۆۋەندىكى خەۋەرنى تەكشۈر:
- ئەگەر بۇ خەۋەر خىتاينىڭ ھەربىي ئۆزگىرىشى/تەرەققىياتى، سىياسىتى، دىپلوماتىيەسى ياكى ئىقتىسادىغا مۇناسىۋەتلىك بولمىسا (مەسىلەن: تەنتەربىيە، كۆڭۈل ئېچىش، ئادەتتىكى ھاۋارايى ياكى خىتايغا مۇناسىۋەتسىز باشقا دۆلەت خەۋىرى بولسا)، پەقەت بىرلا سۆز ياز: SKIP

- ئەگەر خىتاينىڭ ھەربىي، سىياسىي، دىپلوماتىك ياكى ئىقتىسادىي ئىشلىرىغا ئالاقىدار مۇھىم خەۋەر بولسا، توغرا ۋە راۋان ئەدەبىي ئۇيغۇر تىلىدا تۆۋەندىكى قېلىپ بويىچە ياز:

🏷 تۈرى: (تۆۋەندىكىدىن بىرىنى تاللا: ⚔️ ھەربىي تەرەققىيات | 🌐 سىياسەت ۋە دىپلوماتىيە | 💹 ئىقتىساد ۋە تېخنىكا)
📰 ماۋزۇ: (ماۋزۇنى ئۇيغۇرچىغا ئېنىق تەرجىمە قىل)
📌 مۇھىم نۇقتىلار: (خەۋەردىكى ئەڭ مۇھىم 3 نۇقتىنى كونكرېت سان-سىفىر ۋە پاكىتلار بىلەن يىغىنچاقلا)
🔍 تەھلىل: (بۇ ئۆزگىرىش ياكى قارارنىڭ خىتاي ئۈچۈن قانداق ئىستراتېگىيەلىك ئەھمىيىتى ۋە تەسىرى بارلىقى ھەققىدە 1-2 جۈملە تەھلىل ياز)

مەنبە: {source_name}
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
                return response.text.strip()
        except Exception as e:
            print(f"Model {model_name} failed: {e}")
            last_error = e
            time.sleep(2)
    raise last_error


def main():
    sent_urls = load_sent_urls()
    sent_set = set(sent_urls)
    sent_count = 0

    for source_name, rss_url in RSS_FEEDS.items():
        print(f"Checking {source_name}...")
        feed = feedparser.parse(rss_url)
        for entry in feed.entries[:10]:
            if sent_count >= 5:
                break

            link = entry.get("link")
            title = entry.get("title", "")
            summary = entry.get("summary", "")
            if not link or link in sent_set:
                continue

            if not is_china_relevant(source_name, title, summary):
                continue

            downloaded = trafilatura.fetch_url(link)
            article_text = trafilatura.extract(downloaded) if downloaded else None
            if not article_text:
                article_text = summary if summary else title

            try:
                result = analyze_and_summarize(source_name, title, article_text)
                if result.upper().startswith("SKIP"):
                    print(f"Skipped irrelevant news: {title}")
                    sent_urls.append(link)
                    sent_set.add(link)
                    continue

                msg = f"{result}\n\n🔗 مەنبە ({source_name}): {link}"
                if send_telegram_message(msg):
                    send_telegram_voice(result)
                    sent_urls.append(link)
                    sent_set.add(link)
                    sent_count += 1
                time.sleep(4)
            except Exception as e:
                print(f"Error processing {link}: {e}")

    save_sent_urls(sent_urls)


if __name__ == "__main__":
    main()
