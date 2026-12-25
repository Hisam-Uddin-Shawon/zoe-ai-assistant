# -*- coding: utf-8 -*-
"""
My AI assistant — desktop app (step 3: learns by itself)

What's new:
- Retrains on the PC by itself (no Colab needed). commands.csv is its "memory"
- Confidently understood commands are remembered automatically (can be turned off in settings)
- If it misunderstands, press ✗ and pick the right action; it learns right away
- Remembers habits (habits.json): what you do when, which songs you play most
- You can teach your own routines:  shikho: kaj shuru = chrome kholo tarpor gmail kholo
- To see all routines type:  routine
- Gemini: with an API key in gemini_key.txt, Gemini explains commands it doesn't understand and the model learns them;
  to ask directly:  gemini: python e loop ki?
- 📎 to ask about an image, "chobi banao: ..." to make an image, 🔊 to hear the answer (via Gemini)
- The dropdown's '➕ New kind of task' creates new skills without code; to see them type:  skills
- 🎤 button or Ctrl+Space: spoken commands in Bangla/English (Edge's voice service, needs internet)

Run:     python app.py
Needs:   commands.csv (or my_model.joblib) in this folder
"""

import csv
import base64
import ctypes
import datetime
import hashlib
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import tempfile
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

APP_VERSION = "1.8.2"
ASSISTANT_NAME = "Zoe"   # Assistant's default name (can also be changed in the app's settings)
CREATOR_FULL_NAME = "Hisam Uddin (Shawon)"   # Zoe says this full name when someone asks
CREATOR_SHORT_NAMES = ["Shawon", "Hisam"]     # The app page shows these names in rotation

FROZEN = getattr(sys, "frozen", False)                      # Running as a frozen .exe?
BUNDLE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("ZOE_DATA"):
    LOCAL_HOME = os.environ["ZOE_DATA"]
elif FROZEN:
    LOCAL_HOME = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "Zoe")
else:
    LOCAL_HOME = os.path.dirname(os.path.abspath(__file__))
os.makedirs(LOCAL_HOME, exist_ok=True)

# If the data was moved elsewhere (Google Drive, OneDrive, D: drive...), its path is stored in this small file
LOCATION_FILE = os.path.join(LOCAL_HOME, "data_location.txt")
SOURCE_POINTER = os.path.join(LOCAL_HOME, "source_folder.txt")   # The build script writes down where app.py is
JOIN_SHARED_FILE = os.path.join(LOCAL_HOME, "join_shared.txt")  # Installed from a shared folder: join it
HUB_FILE = os.path.join(LOCAL_HOME, "hub.json")                 # The installer writes down the online hub's address
HUB_DIR = os.path.join(LOCAL_HOME, "hub_cache")                 # Other people's learning from the hub (on this PC)
MISSING_LOCATION = None
HERE = LOCAL_HOME


def find_moved_data(target, seconds=6.0):
    """If the data folder was moved (e.g. from "My Drive/Zoe" to "My Drive/Zoe AI/Zoe"), find it on the same drive."""
    base = os.path.dirname(os.path.normpath(target))
    while base and not os.path.isdir(base):
        parent = os.path.dirname(base)
        if parent == base:
            return None
        base = parent
    if not base or os.path.dirname(base) == base:      # Never search a whole drive (C:\)
        return None
    wanted = os.path.basename(os.path.normpath(target)).lower()
    stop_at = time.monotonic() + seconds
    found = []
    for folder, dirs, files in os.walk(base):
        if time.monotonic() > stop_at:
            break
        depth = folder[len(base):].count(os.sep)
        dirs[:] = [] if depth >= 3 else [d for d in dirs if not d.startswith((".", "$")) and d.lower() not in ("node_modules", "chats")]
        if "commands.csv" in files and ("settings.json" in files or "my_model.joblib" in files):
            found.append(folder)
    if not found:
        return None
    found.sort(key=lambda f: (os.path.basename(f).lower() != wanted, f.count(os.sep)))
    return found[0]


try:
    with open(LOCATION_FILE, encoding="utf-8-sig") as _f:
        _target = _f.read().strip()
    if _target:
        if os.path.isdir(_target):
            HERE = _target                  # All of Zoe's learning and data live here
        else:
            _moved = find_moved_data(_target)
            if _moved:                      # The folder was moved: remember the new path
                HERE = _moved
                with open(LOCATION_FILE, "w", encoding="utf-8") as _f:
                    _f.write(_moved)
            else:
                MISSING_LOCATION = _target  # The drive isn't available right now (e.g. Google Drive hasn't started)
except OSError:
    pass
DATA_FILE = os.path.join(HERE, "commands.csv")
BACKUP_FILE = os.path.join(HERE, "commands_backup.csv")
MODEL_FILE = os.path.join(HERE, "my_model.joblib")
NOTES_FILE = os.path.join(HERE, "notes.txt")
UNKNOWN_FILE = os.path.join(HERE, "unknown.txt")
ERROR_LOG = os.path.join(HERE, "error_log.txt")
SETTINGS_FILE = os.path.join(HERE, "settings.json")
REMINDERS_FILE = os.path.join(HERE, "reminders.json")
NOTIFICATIONS_FILE = os.path.join(HERE, "notifications.json")
HABITS_FILE = os.path.join(HERE, "habits.json")
CHATS_DIR = os.path.join(HERE, "chats")                    # Each chat in its own file
CHAT_IMAGES_DIR = os.path.join(CHATS_DIR, "images")
CONVO_FILE = os.path.join(HERE, "conversations.jsonl")   # Every conversation with Gemini (memory)
ROUTINES_FILE = os.path.join(HERE, "routines.json")
SKILLS_FILE = os.path.join(HERE, "custom_skills.json")
GEMINI_KEY_FILE = os.path.join(HERE, "gemini_key.txt")
# On startup the app fetches the list of available models from Google by itself (saved in gemini_models.json).
# This list is only used when the list can't be fetched from Google.
# If a model is busy (503) or out of quota (429), try the next; skip retired models (404).
GEMINI_MODELS = [
    "gemini-flash-lite-latest",   # lite models are less crowded and answer faster
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-flash-latest",
]
GEMINI_TIMEOUT = 15   # If no answer within this many seconds, move to the next model
GEMINI_TOTAL = {"text": 40}   # At most this many seconds across all models; then answer offline
# ------------------------------------------------------------------
# Each Windows user's Zoe is protected by its own door (port) and secret key (token)
# ------------------------------------------------------------------
def _user_port():
    import getpass
    import zlib
    try:
        who = getpass.getuser()
    except Exception:
        who = "zoe"
    return 8765 + zlib.crc32(who.encode("utf-8")) % 300


PORT = int(os.environ.get("ZOE_PORT") or _user_port())
AUTH_DISABLED = os.environ.get("ZOE_NO_AUTH") == "1"      # Only for testing
TOKEN_FILE = os.path.join(LOCAL_HOME, "access_token.txt")   # In this user's own folder, never shared


def _load_token():
    import secrets
    try:
        with open(TOKEN_FILE, encoding="utf-8") as f:
            token = f.read().strip()
        if len(token) >= 20:
            return token
    except OSError:
        pass
    token = secrets.token_urlsafe(32)
    with open(TOKEN_FILE, "w", encoding="utf-8") as f:
        f.write(token)
    return token


TOKEN = _load_token()
PUBLIC_PATHS = {"/logo.svg", "/favicon.ico", "/icon-192.png", "/icon-512.png", "/manifest.json"}

CONFIDENCE_LIMIT = 0.25   # Below this confidence: "didn't understand"
AUTO_LEARN_LIMIT = 0.70   # How confident before remembering on its own
SURE_LIMIT = 0.85         # When online and less confident than this, double-check with Gemini
COMMAND_LIMIT = 0.60      # Above this confidence the own model runs commands; otherwise ask Gemini
MEMORY_MATCH = 0.55       # How closely a question must match to reuse an earlier Gemini answer offline

INTENT_NAMES = {
    "open_app": "অ্যাপ খোলা", "open_website": "ওয়েবসাইট খোলা", "google_search": "গুগলে সার্চ",
    "youtube_play": "ইউটিউবে গান/ভিডিও", "volume_up": "ভলিউম বাড়ানো", "volume_down": "ভলিউম কমানো",
    "mute": "মিউট", "screenshot": "স্ক্রিনশট", "shutdown": "শাটডাউন", "restart": "রিস্টার্ট",
    "lock": "লক", "tell_time": "সময় বলা", "tell_date": "তারিখ বলা", "set_reminder": "রিমাইন্ডার",
    "take_note": "নোট রাখা", "open_folder": "ফোল্ডার খোলা", "greeting": "শুভেচ্ছা",
    "about_self": "নিজের পরিচয়", "thanks": "ধন্যবাদ", "chat": "কথাবার্তা/প্রশ্ন",
    "creator": "নির্মাতার পরিচয়", "close_app": "অ্যাপ/সাইট বন্ধ করা",
    "play_pause": "গান/ভিডিও থামানো-চালানো", "next_track": "পরের গান", "previous_track": "আগের গান", "brightness_up": "উজ্জ্বলতা বাড়ানো", "brightness_down": "উজ্জ্বলতা কমানো", "wifi_on": "Wi-Fi চালু", "wifi_off": "Wi-Fi বন্ধ", "bluetooth_on": "Bluetooth চালু", "bluetooth_off": "Bluetooth বন্ধ", "find_file": "ফাইল খোঁজা", "type_text": "লেখা টাইপ করা", "window_minimize": "উইন্ডো ছোট করা", "window_maximize": "উইন্ডো বড় করা", "window_left": "উইন্ডো বাম পাশে", "window_right": "উইন্ডো ডান পাশে", "show_desktop": "ডেস্কটপ দেখানো", "read_clipboard": "কপি করা লেখা পড়া", "send_enter": "পাঠানো (Enter চাপা)", "run_cell": "খোলা সেল চালানো", "run_all_cells": "সব সেল চালানো", "open_chat": "কারো চ্যাট খোলা", "message_person": "কাউকে মেসেজ পাঠানো", "translate_clipboard": "কপি করা লেখা অনুবাদ", "screen_task": "স্ক্রিন দেখে কাজ করা", "site_browser": "কোন সাইট কোন ব্রাউজারে খুলবে, শিখে রাখা", "call_person": "WhatsApp-এ কাউকে কল/ভিডিও কল", "phone_task": "ফোনে কিছু করানো (কল, WhatsApp, YouTube)", "open_file": "ফাইল খোলা (Word/Excel/PDF…)", "new_document": "নতুন ফাঁকা ডকুমেন্ট/শিট", "settings_page": "Windows সেটিংসের নির্দিষ্ট পাতা", "camera": "ক্যামেরায় ছবি/ভিডিও", "screen_record": "স্ক্রিন রেকর্ড শুরু/বন্ধ", "in_app": "খোলা অ্যাপের ভেতরে কাজ",
}
INTENT_NAMES_EN = {
    "open_app": "Open an app", "open_website": "Open a website", "google_search": "Google search",
    "youtube_play": "YouTube music/video", "volume_up": "Volume up", "volume_down": "Volume down",
    "mute": "Mute", "screenshot": "Screenshot", "shutdown": "Shut down", "restart": "Restart",
    "lock": "Lock", "tell_time": "Tell the time", "tell_date": "Tell the date", "set_reminder": "Reminder",
    "take_note": "Take a note", "open_folder": "Open a folder", "greeting": "Greeting",
    "about_self": "About yourself", "thanks": "Thanks", "chat": "Conversation/question",
    "creator": "Who made Zoe", "close_app": "Close an app or website",
    "play_pause": "Pause/play music", "next_track": "Next track", "previous_track": "Previous track", "brightness_up": "Brightness up", "brightness_down": "Brightness down", "wifi_on": "Wi-Fi on", "wifi_off": "Wi-Fi off", "bluetooth_on": "Bluetooth on", "bluetooth_off": "Bluetooth off", "find_file": "Find a file", "type_text": "Type text", "window_minimize": "Minimize window", "window_maximize": "Maximize window", "window_left": "Window to the left", "window_right": "Window to the right", "show_desktop": "Show desktop", "read_clipboard": "Read copied text", "send_enter": "Send (press Enter)", "run_cell": "Run the open cell", "run_all_cells": "Run all cells", "open_chat": "Open someone's chat", "message_person": "Message someone", "translate_clipboard": "Translate copied text", "screen_task": "Do it by looking at the screen", "site_browser": "Remember which browser a site opens in", "call_person": "Call someone on WhatsApp (voice/video)", "phone_task": "Do something on the phone (call, WhatsApp, YouTube)", "open_file": "Open a file (Word/Excel/PDF…)", "new_document": "New blank document/sheet", "settings_page": "Open a Windows Settings page", "camera": "Take a photo/video with the camera", "screen_record": "Start/stop screen recording", "in_app": "Do something inside the app that's open",
}
CHAT_INTENTS = {"greeting", "about_self", "thanks", "chat", "creator"}   # These are conversation, not actions
NOT_HABITS = {"greeting", "about_self", "thanks", "chat", "creator", "shutdown", "restart"}

FILE_LOCK = threading.RLock()
TRAIN_LOCK = threading.Lock()
model = None
LOCAL = threading.local()   # UI language of each request (bn / en)


LAST_LANG = ["bn"]          # Language the app page was in last time (for the tray and background jobs)


def T(bangla, english):
    """English text when the UI language is English, otherwise Bangla."""
    return english if getattr(LOCAL, "lang", LAST_LANG[0]) == "en" else bangla


def pick(value):
    """Pick the current language from a (Bangla, English) pair or {"bn":..,"en":..}."""
    if isinstance(value, dict):
        return T(value.get("bn", ""), value.get("en", value.get("bn", "")))
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return T(value[0], value[1])
    return value


# ------------------------------------------------------------------
# Settings (settings.json) — changeable from the app's ⚙
# ------------------------------------------------------------------
DEFAULT_SETTINGS = {
    "assistant_name": ASSISTANT_NAME,
    "gemini_enabled": True,      # Whether to use Gemini when online
    "auto_learn": True,          # Whether to remember confident commands on its own
    "speech_voice": "Kore",      # Gemini's voice
    "reminder_popup": True,      # Windows pop-up for reminders
    "wake_word": False,          # Wake up on "Hey Zoe" (has to be turned on)
    "seen_version": "",          # Which version's "What's new" has been shown
    "browser": "",               # Which browser opens websites ("" = Windows default)
    "browser_profile": "",       # Which Chrome/Edge profile (e.g. "Profile 1")
    "colab_account": "",         # Colab account to use when none is named
    "reminder_sound": True,      # Sound for reminders
    "dnd": False,                # Do Not Disturb: no pop-ups or sounds, only stored in notifications
    # Shared learning (with other users)
    "shared_folder": "",         # Shared Google Drive folder ("" = off)
    "hub_url": "",               # Online hub address (comes from the installer automatically)
    "hub_off": False,            # True after leaving the hub
    "share_commands": True,      # Share this user's command learning (personal parts stripped)
    "share_skills": True,        # Share this user's skills and routines
    "share_memory": True,        # Share this user's Gemini conversation memory
    "use_shared": True,          # Use other people's learning
    "contributor_id": "",        # This user's own folder name inside the shared folder (auto-created)
    "contributor_name": "",      # Display name shown to other users
    "onboarded": False,          # Whether the first-run welcome screen has been shown
    "notified_version": "",      # Which new version has already been announced
}
SPEECH_VOICES = ["Kore", "Puck", "Charon", "Aoede", "Fenrir", "Leda", "Orus", "Zephyr"]


def settings():
    saved = read_json(SETTINGS_FILE, {})
    return {k: saved.get(k, v) for k, v in DEFAULT_SETTINGS.items()}


def setting(key):
    return settings()[key]


def update_settings(changes):
    if "assistant_name" in (changes or {}):
        threading.Thread(target=lambda: (time.sleep(1), stop_wake()), daemon=True).start()   # Listen again with the new name
    current = settings()
    for key, value in (changes or {}).items():
        if key not in DEFAULT_SETTINGS:
            continue
        if isinstance(DEFAULT_SETTINGS[key], bool):
            current[key] = bool(value)
        elif key == "assistant_name":
            value = re.sub(r"\s+", " ", str(value)).strip()[:24]
            current[key] = value or ASSISTANT_NAME
        elif key == "speech_voice" and value in SPEECH_VOICES:
            current[key] = value
        elif key == "contributor_name":
            current[key] = re.sub(r"\s+", " ", str(value)).strip()[:30]
        elif key in ("shared_folder", "contributor_id", "notified_version", "hub_url", "seen_version", "browser", "browser_profile", "colab_account"):
            current[key] = str(value)
    with FILE_LOCK:
        write_json(SETTINGS_FILE, current)
    return current


def name():
    return setting("assistant_name") or ASSISTANT_NAME


def read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, data):
    """Write everything to a side file first, then swap in one step, so nobody ever reads a half-written file."""
    temp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    for _ in range(8):
        try:
            os.replace(temp, path)
            return
        except PermissionError:                          # Google Drive or an antivirus is holding the file: try again shortly
            time.sleep(0.15)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    try:
        os.remove(temp)
    except OSError:
        pass


# ------------------------------------------------------------------
# Learning: build the model from commands.csv, add new examples
# ------------------------------------------------------------------
def read_examples():
    rows = []
    with FILE_LOCK, open(DATA_FILE, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text, intent = (row.get("text") or "").strip().lower(), (row.get("intent") or "").strip()
            if text and intent:
                rows.append((text, intent))
    return rows


# ---- Extra training: generate thousands of examples phrased many ways (Bangla, Banglish, English) ----
AUG_APPS = ["whatsapp", "telegram", "word", "excel", "powerpoint", "vs code", "spotify", "discord", "zoom", "camera",
            "calculator", "notepad", "paint", "settings", "task manager", "file explorer", "photos", "clock", "microsoft store",
            "steam", "vlc", "obs", "photoshop", "chrome", "edge", "firefox", "teams", "outlook", "terminal", "pycharm",
            "হোয়াটসঅ্যাপ", "টেলিগ্রাম", "ক্যালকুলেটর", "নোটপ্যাড", "ক্যামেরা", "ওয়ার্ড"]
AUG_SITES = ["youtube", "facebook", "instagram", "gmail", "github", "chatgpt", "linkedin", "twitter", "netflix", "google drive",
             "colab", "wikipedia", "ইউটিউব", "ফেসবুক"]
AUG_NAMES = ["rahim", "karim", "shin", "ece lord", "ammu", "abbu", "nusrat", "tanvir", "sakib", "riya", "john", "boss", "রহিম", "মা"]
AUG_MSGS = ["hi", "kemon acho", "ami asbo", "are you coming", "call me later", "dinner ready", "ami ektu late hobo", "ok thanks",
            "আমি আসছি", "কাল দেখা হবে", "meeting kokhon", "happy birthday"]
AUG_SONGS = ["dandelions", "arijit singh", "tum hi ho", "lofi music", "shape of you", "habib wahid", "coke studio bangla",
             "believer", "relaxing music", "আমার সোনার বাংলা", "funny videos", "python tutorial"]
AUG_TOPICS = ["photosynthesis", "black hole", "machine learning", "the moon", "gravity", "inflation", "rainbow", "python",
              "climate change", "dna", "bitcoin", "the internet"]
AUG_QUERIES = ["bitcoin price", "dhaka weather", "cricket score", "laptop price in bd", "today's news", "dollar rate",
               "best restaurants near me", "flight to cox's bazar", "iphone 16 price", "exam routine 2026"]
AUG_FILES = ["resume", "cv", "project report", "assignment", "invoice", "vocabulary", "notes", "thesis", "photo album", "budget sheet"]
AUG_TEMPLATES = {
    "open_app": ["open {a}", "launch {a}", "start {a}", "run {a}", "open app {a}", "open the {a} app", "can you open {a}",
                 "please open {a}", "{a} open koro", "{a} kholo", "{a} khulo", "{a} ta kholo", "{a} app ta kholo", "{a} chalu koro",
                 "{a} open kore dao", "{a} খোলো", "{a} চালু করো", "{a} টা খুলে দাও", "amar {a} ta kholo", "go to {a} app",
                 "{a}", "{a} kholo to", "{a} ta kholo to", "{a} on koro", "{a} ta on koro", "{a} ta ektu kholo", "whatsapp ta kholo", "whatsapp open koro"],
    "close_app": ["close {a}", "quit {a}", "exit {a}", "close the {a} app", "{a} bondho koro", "{a} close koro",
                  "{a} ta bondho kore dao", "{a} বন্ধ করো", "{a} টা বন্ধ করে দাও", "{a} theke ber hou", "{s} bondho koro", "close {s}",
                  "{a} kete dao", "{a} ta kete dao", "{s} ta kete dao", "{a} কেটে দাও", "exit {a}", "{a} off koro"],
    "open_website": ["open {s}", "go to {s}", "open {s} website", "{s} site e jao", "{s} kholo", "{s} open koro", "{s} খোলো",
                     "take me to {s}", "{s} e dhuko", "open {s} on chrome"],
    "open_chat": ["open {n}'s chat", "open chat with {n}", "open conversation of {n}", "open {n} chat", "{n} er chat kholo",
                  "{n} er sathe chat kholo", "whatsapp e {n} er chat kholo", "open {n}'s whatsapp chat", "go to {n}'s inbox",
                  "{n} এর চ্যাট খোলো", "{n}-এর চ্যাট টা খুলে দাও", "{n} er inbox e jao", "show my chat with {n}",
                  "open messenger chat of {n}", "insta te {n} er chat kholo"],
    "message_person": ["{n} k msg dao {m}", "{n} ke msg dao je {m}", "{n} ke janiye dao {m}", "{n} k bolo {m}",
                       "{n} re bolo {m}", "{n} ke ekta message pathao: {m}", "message {n}: {m}", "send {n} a message saying {m}", "{n} ke message dao: {m}", "{n} ke bolo {m}",
                       "{n} ke whatsapp e likho {m}", "text {n} that {m}", "send whatsapp message to {n}: {m}",
                       "{n} কে মেসেজ দাও: {m}", "{n} কে বলো {m}", "tell {n} {m}", "{n} ke janao je {m}", "dm {n}: {m}",
                       "send {m} to {n}", "{n} ke {m} likhe pathao"],
    "youtube_play": ["play {m2} on youtube", "play {m2}", "youtube e {m2} chalao", "{m2} gan ta chalao", "search {m2} on youtube",
                     "youtube e {m2} khojo", "open youtube and play {m2}", "play {m2} song", "{m2} bajao", "ইউটিউবে {m2} চালাও"],
    "google_search": ["khuje dekho {q}", "google koro {q}", "search for {q}", "google e khojo {q}", "{q} google koro",
                      "search google for {q}", "{q} search koro", "গুগলে খোঁজো {q}", "look up {q}", "find {q} online"],
    "chat": ["what is {t}", "why is {t}", "how does {t} work", "{t} ki", "{t} keno hoy", "explain {t}", "tell me about {t}",
             "{t} somporke bolo", "{t} কী", "{t} সম্পর্কে বলো", "who is {t}", "what are {t}"],
    "volume_down": ["sound kom koro", "awaj kom koro", "volume kom koro", "volume ta komao", "শব্দ কমাও", "turn the volume down",
                    "sound ta ektu komiye dao", "awaj ta kom"],
    "volume_up": ["sound beshi koro", "awaj barao", "volume ta barao", "শব্দ বাড়াও", "turn the volume up", "sound ta ektu bariye dao"],
    "mute": ["volume off koro", "sound off koro", "awaj bondho koro", "mute kore dao", "শব্দ বন্ধ করো", "silent koro", "turn off the sound"],
    "find_file": ["where is my {f}", "{f} kothay", "find {f}", "{f} file ta kothay ache", "amar {f} khuje dao", "locate my {f}",
                  "{f} কোথায়", "search for my {f} file"],
    "open_folder": ["open documents", "open downloads", "open desktop folder", "downloads e jao", "documents folder kholo",
                    "pictures folder ta kholo", "open my videos folder", "ডাউনলোড ফোল্ডার খোলো"],
    "wifi_off": ["net bondho koro", "internet ta bondho kore dao", "wifi bondho kore dao", "wifi ta off kore dao", "internet bondho koro", "ওয়াইফাই টা বন্ধ করে দাও", "turn wifi off",
                 "net off kore dao"],
    "bluetooth_off": ["bluetooth bondho kore dao", "bluetooth ta off koro", "ব্লুটুথ টা বন্ধ করো", "turn bluetooth off"],
    "type_text": ["type {m}", "type: {m}", "{m} likhe dao", "likho: {m}", "write {m}", "{m} type koro", "টাইপ করো: {m}"],
}


def augmented_examples():
    import random
    rng = random.Random(7)
    rows = []
    for intent, templates in AUG_TEMPLATES.items():
        made = set()
        for template in templates:
            for _ in range(6):
                text = template.format(a=rng.choice(AUG_APPS), s=rng.choice(AUG_SITES), n=rng.choice(AUG_NAMES), m=rng.choice(AUG_MSGS),
                                       m2=rng.choice(AUG_SONGS), f=rng.choice(AUG_FILES),
                                       t=rng.choice(AUG_TOPICS), q=rng.choice(AUG_QUERIES))
                made.add(text.lower())
        rows += [(t, intent) for t in sorted(made)]
    return rows


def train():
    """Retrain from commands.csv (~1-3 seconds)."""
    global model
    with TRAIN_LOCK:
        rows = merged_examples()
        taught = {t for t, _ in rows}
        extra = [(t, i) for t, i in augmented_examples() if t not in taught and (i in ACTIONS or i in CHAT_INTENTS)]
        exact_rows = list(rows)
        rows = rows + extra
        new_model = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
            LogisticRegression(max_iter=2000, C=10),
        )
        new_model.fit([r[0] for r in rows], [r[1] for r in rows])
        joblib.dump(new_model, MODEL_FILE)
        model = new_model
        build_exact(exact_rows)
        try:
            SEEN_DATA_MTIME[0] = os.path.getmtime(DATA_FILE)
        except OSError:
            pass
        return len(rows)


SEED_CHAT = [
    "what is the capital of france", "explain machine learning simply", "tell me a joke",
    "how does the internet work", "can you help me write an email", "what should i eat for dinner",
    "ekta golpo bolo", "amake ekta kobita shonao", "python e loop ki", "tomar mote kon phone valo",
    "পৃথিবী কত বড়", "আমাকে একটা গল্প বলো", "বাংলাদেশের রাজধানী কী", "একটা কৌতুক বলো",
    "how are you feeling today", "what do you think about ai", "biggan er ekta mojar tottho bolo",
    "আমাকে ইংরেজি শেখাও", "meaning of life ki", "why is the sky blue",
]


SEED_CREATOR = [
    "tomake ke banaise", "tomake ke baniyeche", "tomar creator ke", "tomar nirmata ke", "tomake ke toiri koreche",
    "তোমাকে কে বানিয়েছে", "তোমার নির্মাতা কে", "তোমাকে কে তৈরি করেছে",
    "who made you", "who built you", "who created you", "who is your creator", "who developed you",
]


SEED_SMALLTALK = [   # Everyday small talk: understood even without Gemini
    "valo acho", "bhalo acho", "valo aso", "tumi valo acho", "kemon aso", "kemon achen", "apni kemon achen",
    "ki koro", "ki korcho", "ki korteso", "ki khobor tomar", "ki obostha tomar", "ভালো আছো", "তুমি ভালো আছো",
    "কেমন আছেন", "কী করো", "কী খবর", "what's up", "whats up", "how are you", "how r u", "how are you doing",
    "how's it going", "sup", "good night", "good evening", "শুভ সকাল", "শুভ রাত্রি",
]


SEED_CLOSE = [   # Closing apps/sites (not shutting down the PC, that's shutdown)
    "youtube bondho koro", "youtube close koro", "yt bondho koro", "close youtube", "close yt", "youtube ta kete dao",
    "facebook bondho koro", "close facebook", "notepad bondho koro", "close notepad", "notepad ta close koro",
    "calculator bondho koro", "close the calculator", "chrome bondho koro", "close chrome", "edge close koro",
    "whatsapp bondho koro", "close whatsapp", "word ta bondho koro", "spotify bondho koro", "close this app",
    "ইউটিউব বন্ধ করো", "নোটপ্যাড বন্ধ করো", "ফেসবুক বন্ধ করো", "ক্রোম বন্ধ করো", "হোয়াটসঅ্যাপ বন্ধ করো",
    "gmail ta bondho koro", "explorer bondho koro", "folder ta bondho koro", "vlc bondho koro", "paint close koro",
]


SEED_SHUTDOWN = ["pc bondho koro", "computer bondho koro", "laptop bondho koro", "pc off koro", "পিসি বন্ধ করো",
                 "কম্পিউটার বন্ধ করো", "ল্যাপটপ বন্ধ করো", "turn off the pc", "turn off my computer"]


SEED_INTENTS = {   # Starter examples for new actions: added when an action has no example at all
    "play_pause": ["gaan thamao", "gan ta pause koro", "pause koro", "music pause koro", "abar chalao", "resume koro",
                   "pause the music", "pause the song", "resume the music", "play pause", "video ta thamao",
                   "গান থামাও", "গানটা আবার চালাও", "ভিডিও থামাও", "pause", "resume"],
    "next_track": ["porer gaan", "porer gan chalao", "next song", "next track", "next gaan", "skip koro", "gaan ta skip koro",
                   "skip this song", "play the next song", "পরের গান", "পরের গানটা চালাও", "next video"],
    "previous_track": ["ager gaan", "ager gan ta chalao", "previous song", "previous track", "go back to the previous song",
                       "আগের গান", "আগের গানটা চালাও", "aager video", "last song again"],
    "brightness_up": ["brightness barao", "screen er alo barao", "screen ujjol koro", "increase brightness", "brightness up",
                      "make the screen brighter", "উজ্জ্বলতা বাড়াও", "স্ক্রিনের আলো বাড়াও", "brightness 80 koro",
                      "brightness full koro", "screen ta aro ujjol koro"],
    "brightness_down": ["brightness komao", "screen er alo komao", "screen dim koro", "decrease brightness", "brightness down",
                        "make the screen darker", "উজ্জ্বলতা কমাও", "স্ক্রিনের আলো কমাও", "brightness 30 koro",
                        "screen ta onek ujjol komao", "dim the screen"],
    "wifi_on": ["wifi on koro", "wifi chalu koro", "wifi ta on kore dao", "turn on wifi", "enable wifi", "wifi on",
                "ওয়াইফাই চালু করো", "ওয়াইফাই অন করো", "net on koro", "internet chalu koro"],
    "wifi_off": ["wifi off koro", "wifi bondho koro", "wifi ta off kore dao", "turn off wifi", "disable wifi", "wifi off",
                 "ওয়াইফাই বন্ধ করো", "ওয়াইফাই অফ করো", "net off koro", "internet bondho koro"],
    "bluetooth_on": ["bluetooth on koro", "bluetooth chalu koro", "turn on bluetooth", "enable bluetooth", "bluetooth on",
                     "ব্লুটুথ চালু করো", "ব্লুটুথ অন করো", "bluetooth ta on kore dao"],
    "bluetooth_off": ["bluetooth off koro", "bluetooth bondho koro", "turn off bluetooth", "disable bluetooth", "bluetooth off",
                      "ব্লুটুথ বন্ধ করো", "ব্লুটুথ অফ করো", "bluetooth ta off kore dao"],
    "find_file": ["resume file ta khujo", "amar resume file khuje dao", "find my resume file", "file khujo report",
                  "find the file named budget", "search my files for invoice", "assignment file ta kothay", "pdf ta khuje dao",
                  "ফাইল খুঁজে দাও", "রিপোর্ট ফাইলটা খোঁজো", "find file", "kothay rakhsi photo file ta", "locate my cv file"],
    "type_text": ["type koro hello", "eta type koro: ami asbo", "type this: see you tomorrow", "type kore dao thank you",
                  "type hello world", "টাইপ করো ধন্যবাদ", "এটা টাইপ করো", "type it: good morning", "type koro: ok",
                  "write hello", "write good morning", "write thank you so much", "likho ami aschi", "lekho kal dekha hobe",
                  "hello likhe dao", "লেখো ধন্যবাদ", "ধন্যবাদ লিখে দাও", "write hi and send it", "likhe pathiye dao kemon acho"],
    "open_website": ["open instagram", "instagram kholo", "insta kholo", "open instagram on chrome", "chrome e insta kholo",
                     "open facebook in edge", "open linkedin", "reddit kholo", "open chatgpt", "netflix kholo", "open google maps",
                     "drive kholo", "open wikipedia", "daraz e jao", "ইনস্টাগ্রাম খোলো", "open twitter", "tiktok kholo",
                     "open colab", "gmail kholo chrome e"],
    "open_app": ["go to chrome", "open chrome with my other account", "chrome er onno account kholo", "open chrome profile",
                 "chrome kholo amar gmail diye", "open edge", "chrome kholo"],
    "run_cell": ["run the cell", "run the opened cell", "run this cell", "cell ta run koro", "ei cell ta chalao", "সেলটা চালাও",
                 "execute the cell", "run current cell", "selected cell run koro"],
    "run_all_cells": ["run all cells", "run all", "sob cell run koro", "sob cell chalao", "সব সেল চালাও", "execute all cells",
                      "pura notebook ta run koro", "run every cell"],
    "open_chat": ["shin er chat kholo", "open shin's chat", "open chat with shin", "shin ke instagram e kholo", "rafi er inbox kholo",
                  "open my chat with rafi on messenger", "শিনের চ্যাট খোলো", "rafi er whatsapp chat kholo", "go to shin's dm",
                  "shin er dm open koro", "রাফির ইনবক্স খোলো", "open rafi on whatsapp"],
    "message_person": ["shin ke message dao hi", "send hi to shin", "message rafi saying hello", "shin ke likho kemon acho",
                       "rafi ke whatsapp e bolo ami asbo", "text shin good night", "শিনকে মেসেজ দাও হাই", "tell shin i am coming",
                       "rafi ke instagram e pathao valo achi", "shin ke janao ami late hobo", "message shin: see you soon",
                       "রাফিকে লিখে পাঠাও কাল দেখা হবে"],
    "send_enter": ["send it", "send koro", "send kore dao", "send the message", "message ta pathao", "pathiye dao", "pathao",
                   "পাঠাও", "পাঠিয়ে দাও", "মেসেজটা পাঠাও", "press enter", "enter chapo", "enter dao", "hit enter", "ok send",
                   "now send it", "send"],
    "window_minimize": ["minimize koro", "window ta minimize koro", "window choto koro", "minimize this window",
                        "minimize the window", "উইন্ডো ছোট করো", "উইন্ডোটা মিনিমাইজ করো", "eta choto koro"],
    "window_maximize": ["maximize koro", "window ta maximize koro", "window boro koro", "maximize the window",
                        "make the window bigger", "উইন্ডো বড় করো", "উইন্ডোটা ম্যাক্সিমাইজ করো", "eta boro koro"],
    "window_left": ["window ta bam pashe nao", "window bam e sorao", "snap left", "move the window to the left",
                    "বাম পাশে নাও", "উইন্ডো বাম পাশে রাখো", "left side e rakho"],
    "window_right": ["window ta dan pashe nao", "window dane sorao", "snap right", "move the window to the right",
                     "ডান পাশে নাও", "উইন্ডো ডান পাশে রাখো", "right side e rakho"],
    "show_desktop": ["sob minimize koro", "desktop dekhao", "show desktop", "show me the desktop", "minimize everything",
                     "ডেস্কটপ দেখাও", "সব উইন্ডো ছোট করো", "sob window choto koro"],
    "read_clipboard": ["copy kora lekha ta poro", "clipboard e ki ache", "ki copy korechi", "read my clipboard",
                       "what did i copy", "read the copied text", "কপি করা লেখাটা পড়ো", "ক্লিপবোর্ডে কী আছে", "copy kora ta dekhao"],
    "translate_clipboard": ["copy kora lekha ta onubad koro", "clipboard translate koro", "translate my clipboard",
                            "translate what i copied", "translate the copied text to english", "copy kora ta banglay onubad koro",
                            "কপি করা লেখাটা অনুবাদ করো", "কপি করা লেখা ইংরেজিতে অনুবাদ করো", "copy kora ta english e translate koro"],
}


def seed_chat_examples():
    """Seed starter examples (once) for "conversation" and "who made you" intents."""
    if not os.path.exists(DATA_FILE):
        return
    with FILE_LOCK:
        rows = read_examples()
        changed = False
        if not any(intent == "chat" for _, intent in rows):
            rows += [(q, "chat") for q in SEED_CHAT]
            changed = True
        if not any(intent == "creator" for _, intent in rows):
            rows = [r for r in rows if r[0] not in SEED_CREATOR]   # Remove it if it was learned earlier as a different action
            rows += [(q, "creator") for q in SEED_CREATOR]
            changed = True
        known = {t for t, _ in rows}
        missing = [(q, "greeting") for q in SEED_SMALLTALK if q not in known]
        if not any(intent == "close_app" for _, intent in rows):
            missing += [(q, "close_app") for q in SEED_CLOSE if q not in known]
            missing += [(q, "shutdown") for q in SEED_SHUTDOWN if q not in known]
        # If "send it" was wrongly learned as typing earlier (before "send" existed), remove and fix it
        wrong = {q for q in SEED_INTENTS["send_enter"]}
        cells = set(SEED_INTENTS["run_cell"]) | set(SEED_INTENTS["run_all_cells"])
        fixed = [r for r in rows if not (r[0] in wrong and r[1] == "type_text") and not (r[0] in cells and r[1] == "send_enter")]
        if len(fixed) != len(rows):
            rows, changed = fixed, True
            known = {t for t, _ in rows}
        for intent, examples in SEED_INTENTS.items():     # New examples (from updates) get added; the user's own teaching is never changed
            missing += [(q, intent) for q in examples if q not in known and (q, intent) not in missing]
        if missing:
            rows += missing
            changed = True
        if changed:
            save_examples(rows)


TRAIN_TIMER = [None]
SEEN_DATA_MTIME = [0.0]      # mtime of the commands.csv the model was last trained on


def watch_shared_learning():
    """Learn here too when another computer's Zoe (via Google Drive) learned something new."""
    while True:
        time.sleep(20)
        try:
            changed = os.path.getmtime(DATA_FILE) > SEEN_DATA_MTIME[0] + 1
        except OSError:
            continue
        if changed and not (TRAIN_TIMER[0] and TRAIN_TIMER[0].is_alive()):
            try:
                train()
            except Exception:
                log_error()


def train_and_share():
    train()
    try:
        export_shared()            # Also send new learning to the shared folder
    except Exception:
        log_error()


def train_in_background(delay=4.0):
    """Retrain only after a few quiet seconds, so the app doesn't slow down while talking."""
    if TRAIN_TIMER[0]:
        TRAIN_TIMER[0].cancel()
    timer = threading.Timer(delay, train_and_share)
    timer.daemon = True
    TRAIN_TIMER[0] = timer
    timer.start()


def save_examples(rows):
    with FILE_LOCK:
        if not os.path.exists(BACKUP_FILE):
            shutil.copy(DATA_FILE, BACKUP_FILE)  # Copy of the original file before the first change
        with open(DATA_FILE, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["text", "intent"])
            writer.writerows(rows)


def learn(text, intent, replace=False):
    """Remember a new example. replace=True deletes older (wrong) examples of the same sentence."""
    text = text.strip().lower()
    if not os.path.exists(DATA_FILE):
        return False  # Learning is impossible without commands.csv
    with FILE_LOCK:
        rows = read_examples()
        if (text, intent) in rows and not replace:
            return False
        if replace:
            rows = [r for r in rows if r[0] != text]
        rows.append((text, intent))
        save_examples(rows)
    return True


# ------------------------------------------------------------------
# Habits: what the user does at what time, most-used items
# ------------------------------------------------------------------
def remember_habit(text, intent):
    if intent in NOT_HABITS or read_json(SKILLS_FILE, {}).get(intent, {}).get("type") == "reply":
        return
    with FILE_LOCK:
        habits = read_json(HABITS_FILE, {"events": []})
        habits["events"].append({"time": datetime.datetime.now().isoformat(timespec="minutes"),
                                 "text": text, "intent": intent})
        habits["events"] = habits["events"][-3000:]
        write_json(HABITS_FILE, habits)


def favorite_youtube_query():
    events = read_json(HABITS_FILE, {"events": []})["events"]
    queries = [re.sub(r"\s+(?:er|এর)$", "", leftover(e["text"])) for e in events if e["intent"] == "youtube_play"]
    queries = [q for q in queries if q]
    return Counter(queries).most_common(1)[0][0] if queries else None


def suggestions():
    """Habit suggestions for around the current time (±1 hour)."""
    hour = datetime.datetime.now().hour
    events = read_json(HABITS_FILE, {"events": []})["events"]
    near = [e["text"] for e in events
            if abs(datetime.datetime.fromisoformat(e["time"]).hour - hour) in (0, 1, 23)]
    return [text for text, count in Counter(near).most_common(4) if count >= 2]


# ------------------------------------------------------------------
# Routines: many tasks with one phrase
# ------------------------------------------------------------------
def routines():
    return read_json(ROUTINES_FILE, {})


def teach_routine(text):
    """Build a routine from 'shikho: kaj shuru = chrome kholo tarpor gmail kholo'."""
    body = re.split(r"^\s*(?:shikho|shekho|learn|শেখো|শিখো)\s*:\s*", text, maxsplit=1)[-1]
    if "=" not in body:
        return T("এভাবে লিখুন:", "Write it like:") + "  shikho: kaj shuru = chrome kholo tarpor gmail kholo"
    name, commands = (part.strip() for part in body.split("=", 1))
    if not name or not commands:
        return T("রুটিনের নাম আর কাজ দুটোই লাগবে।", "A routine needs both a name and commands.")
    with FILE_LOCK:
        data = routines()
        data[name.lower()] = commands
        write_json(ROUTINES_FILE, data)
    return T(f"শিখে নিলাম! এখন থেকে '{name}' বললেই করবো: {commands}", f"Learned! Say '{name}' and I'll do: {commands}")


def all_routines():
    """Own routines + shared routines from others (own wins on a name clash)."""
    data = {k: v["commands"] for k, v in shared_data()["routines"].items()} if setting("use_shared") else {}
    data.update(routines())
    return data


def list_routines():
    data = all_routines()
    if not data:
        return T("এখনো কোনো রুটিন শেখাননি। যেমন লিখুন:", "No routines yet. For example:") + "  shikho: kaj shuru = chrome kholo tarpor gmail kholo"
    return T("আপনার রুটিনগুলো:\n", "Your routines:\n") + "\n".join(f"• {k} → {v}" for k, v in data.items())


# ------------------------------------------------------------------
# Helper lists
# ------------------------------------------------------------------
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
EN_TO_BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

APPS = {
    "notepad": (["notepad", "নোটপ্যাড", "নোট প্যাড"], "notepad"),
    "calculator": (["calculator", "calc", "ক্যালকুলেটর", "ক্যালকুলেটার"], "calc"),
    "paint": (["paint", "পেইন্ট"], "mspaint"),
    "file explorer": (["explorer", "file", "ফাইল"], "explorer"),
    "chrome": (["chrome", "ক্রোম"], "chrome"),
    "edge": (["edge", "এজ"], "msedge"),
    "settings": (["setting", "সেটিং"], "ms-settings:"),
}

SITES = {
    "YouTube": (["youtube", "ইউটিউব", "yt"], "https://www.youtube.com"),
    "Facebook": (["facebook", "ফেসবুক", "fb"], "https://www.facebook.com"),
    "Gmail": (["gmail", "জিমেইল"], "https://mail.google.com"),
    "Google": (["google", "গুগল"], "https://www.google.com"),
    "Instagram": (["instagram", "insta", "ইনস্টাগ্রাম", "ইনস্টা"], "https://www.instagram.com"),
    "Messenger": (["messenger", "মেসেঞ্জার"], "https://www.messenger.com"),
    "WhatsApp Web": (["whatsapp web"], "https://web.whatsapp.com"),
    "LinkedIn": (["linkedin", "লিংকডইন"], "https://www.linkedin.com"),
    "X": (["twitter", "টুইটার", "x.com"], "https://x.com"),
    "Reddit": (["reddit"], "https://www.reddit.com"),
    "TikTok": (["tiktok", "টিকটক"], "https://www.tiktok.com"),
    "ChatGPT": (["chatgpt", "chat gpt"], "https://chatgpt.com"),
    "Gemini": (["gemini web", "gemini site"], "https://gemini.google.com"),
    "Netflix": (["netflix", "নেটফ্লিক্স"], "https://www.netflix.com"),
    "Wikipedia": (["wikipedia", "উইকিপিডিয়া"], "https://www.wikipedia.org"),
    "Google Drive": (["google drive", "drive", "ড্রাইভ"], "https://drive.google.com"),
    "Google Maps": (["google maps", "maps", "map", "ম্যাপ"], "https://maps.google.com"),
    "Google Translate": (["translate", "অনুবাদ"], "https://translate.google.com"),
    "GitHub": (["github"], "https://github.com"),
    "Daraz": (["daraz", "দারাজ"], "https://www.daraz.com.bd"),
    "Amazon": (["amazon"], "https://www.amazon.com"),
    "Prothom Alo": (["prothom alo", "prothomalo", "প্রথম আলো"], "https://www.prothomalo.com"),
    "Colab": (["colab", "কোলাব"], "https://colab.research.google.com"),
}

FOLDERS = {
    "Downloads": ["download", "ডাউনলোড"],
    "Documents": ["document", "ডকুমেন্ট"],
    "Desktop": ["desktop", "ডেস্কটপ"],
    "Pictures": ["picture", "photo", "ছবি", "পিকচার"],
    "Music": ["music", "মিউজিক"],
    "Videos": ["video", "ভিডিও"],
}

# Words dropped from commands (what remains is the search/note/song)
FILLER = set("""
google গুগলে গুগল search সার্চ koro kor করো কর khojo khujo khuje খুঁজে খোঁজো dao daw দাও
look up for it e te তে এ বের
youtube ইউটিউবে ইউটিউব bajao chalao play on চালাও বাজাও shunbo শুনবো শুনতে chai চাই please plz
gaan gan গান song songs music মিউজিক ekta একটা kichu কিছু some
note notes rakho likho likhe rakhe নোট রাখো লিখো লিখে রাখ take a write down save koro মনে রাখো mone
""".split())

SEPARATORS = r"\s+(?:tarpor|tarpore|then|and then|erpor|tarpr)\s+|\s*(?:তারপর|এরপর|তারপরে)\s*|\s*;\s*"
# Two separate tasks joined with "and/ar": "open whatsapp and open rahim's chat", "whatsapp kholo ar youtube e gan chalao"
AND_VERB_AFTER = re.compile(r"\s+(?:and|ar|আর|এবং|abong)\s+(?=(?:open|close|search|play|message|msg|type|write|go\s+to|start|launch|run|"
                            r"take|set|remind|turn|mute|volume|find|minimize|maximize|lock|show)\b)", re.I)
BN_VERB_END = (r"(?:kholo|khulo|khol|khule\s+dao|koro|kore\s+dao|dao|chalao|chalu\s+koro|bondho\s+koro|band\s+koro|"
               r"khojo|khuje\s+dao|baraw|barao|komao|খোলো|খুলো|খুলে\s+দাও|করো|করে\s+দাও|দাও|চালাও|বন্ধ\s+করো|খোঁজো|বাড়াও|কমাও)")


def split_and(step):
    """Split two commands joined by "and/ar" in one sentence (text after ":" of a message is left alone)."""
    if exact_key(step) in EXACT:
        return [step]
    head, colon, tail = step.partition(":")
    parts = AND_VERB_AFTER.split(head)
    pieces = []
    for part in parts:
        bits, rest = [], part
        while True:                                       # "X kholo ar Y chalao" → two tasks
            match = re.search(rf"\b{BN_VERB_END}\s+(?:ar|আর|and|এবং)\s+(?=.*\b{BN_VERB_END}\s*$)", rest, re.I)
            if not match:
                break
            cut = match.start() + len(match.group(0)) - len(re.search(r"\s+(?:ar|আর|and|এবং)\s+$", match.group(0), re.I).group(0))
            bits.append(rest[:cut])
            rest = rest[match.end():]
        bits.append(rest)
        pieces.extend(b.strip() for b in bits if b and b.strip())
    if not pieces:
        return [step]
    if colon:
        pieces[-1] = pieces[-1] + ":" + tail
    return pieces

DAYS_BN = ["সোমবার", "মঙ্গলবার", "বুধবার", "বৃহস্পতিবার", "শুক্রবার", "শনিবার", "রবিবার"]
MONTHS_BN = ["জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই",
             "আগস্ট", "সেপ্টেম্বর", "অক্টোবর", "নভেম্বর", "ডিসেম্বর"]


def bn(number_text):
    return str(number_text).translate(EN_TO_BN)


WORD_RE = re.compile(r"[\w\u0980-\u09FF\u200c\u200d]+")   # Whole words including Bangla vowel signs


def find_in(text, table):
    """The one named first in the sentence ("open instagram where facebook is open" → Instagram). "gmail" inside an email doesn't count."""
    text = EMAIL_RE.sub(" ", text)
    best = None
    for name, (words, value) in table.items():
        for w in words:
            if len(w) <= 3:                                       # So "yt" doesn't match inside "python"
                found = re.search(rf"(?<![\w\u0980-\u09FF]){re.escape(w)}(?![\w\u0980-\u09FF])", text)
            else:
                found = re.search(re.escape(w), text)
            if found and (best is None or found.start() < best[0] or (found.start() == best[0] and len(w) > best[3])):
                best = (found.start(), name, value, len(w))
    return (best[1], best[2]) if best else (None, None)


LEAD_WORDS = set("""open kholo khulo khol খোলো খুলে খোল yt youtube ইউটিউব ইউটিউবে google গুগল গুগলে
n and & then thn tarpor tarpore তারপর এরপর search সার্চ for khojo খোঁজো play chalao bajao koro করো te e""".split())


def leftover(text):
    words = text.split()
    while words and words[0].strip(",.") in LEAD_WORDS:   # "open yt n thn search for X" → drop the opening part, keep X
        words.pop(0)
    return " ".join(w for w in words if w not in FILLER).strip()


def user_folder(name):
    home = os.path.expanduser("~")
    for path in (os.path.join(home, "OneDrive", name), os.path.join(home, name)):
        if os.path.isdir(path):
            return path
    return os.path.join(home, name)


def start(command):
    subprocess.Popen(["cmd", "/c", "start", "", command], shell=False)


def press_media_key(code, times=1):
    for _ in range(times):
        ctypes.windll.user32.keybd_event(code, 0, 0, 0)
        ctypes.windll.user32.keybd_event(code, 0, 2, 0)
        time.sleep(0.02)


def popup(message, title=None, sound=True):
    title = title or name()

    def show():
        if sound:
            try:
                import winsound
                winsound.MessageBeep()
            except Exception:
                pass
        ctypes.windll.user32.MessageBoxW(0, message, title, 0x40 | 0x1000)
    threading.Thread(target=show, daemon=True).start()


# ------------------------------------------------------------------
# Every action
# ------------------------------------------------------------------
# ------------------------------------------------------------------
# All apps installed on the PC (Start menu + Microsoft Store): find and open by name
# ------------------------------------------------------------------
APP_INDEX_FILE = os.path.join(LOCAL_HOME, "apps_index.json")
APP_INDEX = {"apps": [], "at": 0.0}
APP_ALIASES = {   # How people say it → what's in the app's name
    "wa": "whatsapp", "হোয়াটসঅ্যাপ": "whatsapp", "হোয়াটস্যাপ": "whatsapp", "whatsap": "whatsapp", "watsapp": "whatsapp",
    "টেলিগ্রাম": "telegram", "ভিএস কোড": "visual studio code", "vs code": "visual studio code", "vscode": "visual studio code",
    "code": "visual studio code", "ওয়ার্ড": "word", "এক্সেল": "excel", "পাওয়ারপয়েন্ট": "powerpoint", "ppt": "powerpoint",
    "ক্যামেরা": "camera", "ক্যালকুলেটর": "calculator", "স্পটিফাই": "spotify", "ডিসকর্ড": "discord", "জুম": "zoom",
    "টাস্ক ম্যানেজার": "task manager", "task manager": "task manager", "cmd": "command prompt", "terminal": "terminal",
    "ফটো": "photos", "ছবি": "photos", "photo": "photos", "store": "microsoft store", "স্টোর": "microsoft store",
    "messenger": "messenger", "মেসেঞ্জার": "messenger", "ms word": "word", "ms excel": "excel", "photoshop": "photoshop",
    "অফিস": "office", "নোটপ্যাড": "notepad", "পেইন্ট": "paint", "ক্লক": "clock", "ঘড়ি": "clock", "অ্যালার্ম": "clock",
}
OPEN_WORDS = set("""open kholo khulo khol khulun start launch run chalu chalao koro kor kore dao de app apps application program
software ta ti tা er the my amar please plz go to টা টি অ্যাপ অ্যাপটা খোলো খুলুন খুলে দাও চালু করো চালাও এর আমার""".split())


DESKTOP_FIRST = ("whatsapp", "telegram", "spotify", "discord", "zoom", "teams", "skype", "steam", "vlc", "word", "excel",
                 "powerpoint", "outlook", "onenote", "messenger", "netflix", "canva", "notion", "figma", "slack")


def load_app_index(force=False):
    """All apps in Windows' Start menu (re-read every 6 hours)."""
    if not force and APP_INDEX["apps"] and time.time() - APP_INDEX["at"] < 6 * 3600:
        return APP_INDEX["apps"]
    if not force and not APP_INDEX["apps"]:
        saved = read_json(APP_INDEX_FILE, {})
        if saved.get("apps"):
            APP_INDEX.update(apps=saved["apps"], at=saved.get("at", 0.0))
            if time.time() - APP_INDEX["at"] < 6 * 3600:
                return APP_INDEX["apps"]
    if os.name != "nt":
        return APP_INDEX["apps"]
    try:
        raw = powershell("Get-StartApps | Select-Object Name, AppID | ConvertTo-Json -Compress", timeout=40)
        items = json.loads(raw) if raw else []
        if isinstance(items, dict):
            items = [items]
        apps = [{"name": i["Name"], "id": i["AppID"]} for i in items if i.get("Name") and i.get("AppID")]
        if apps:
            APP_INDEX.update(apps=apps, at=time.time())
            write_json(APP_INDEX_FILE, {"apps": apps, "at": APP_INDEX["at"]})
    except Exception:
        log_error()
    return APP_INDEX["apps"]


def app_target(text):
    """Just the app name from a sentence: "open app whatsapp" → "whatsapp"."""
    words = [w for w in WORD_RE.findall(EMAIL_RE.sub(" ", text.lower())) if w not in OPEN_WORDS]
    phrase = " ".join(words).strip()
    names = sorted(APP_ALIASES, key=len, reverse=True)                 # Replace in one pass, longer names first
    pattern = r"(?<![\w\u0980-\u09FF])(" + "|".join(re.escape(n) for n in names) + r")(?![\w\u0980-\u09FF])"
    return re.sub(pattern, lambda m: APP_ALIASES[m.group(1)], phrase)


def best_app(phrase, apps=None):
    """The closest app in the list: exact > starts the same > whole words match > letter similarity."""
    import difflib
    apps = apps if apps is not None else load_app_index()
    phrase = phrase.lower().strip()
    if not phrase or not apps:
        return None, 0.0
    words = phrase.split()
    best, score = None, 0.0
    for app in apps:
        name = app["name"].lower()
        if "uninstall" in name or "help" in name.split():
            continue
        if name == phrase:
            value = 1.0
        elif name.startswith(phrase + " ") or phrase.startswith(name + " "):   # "telegram" → "Telegram Desktop"
            value = 0.92
        elif all(re.search(rf"\b{re.escape(w)}", name) for w in words):
            value = 0.85 - 0.01 * max(0, len(name.split()) - len(words))
        else:                                                         # For typos ("whatsap"), only when very close
            ratio = difflib.SequenceMatcher(None, phrase, name).ratio()
            value = ratio * 0.75 if ratio >= 0.86 else ratio * 0.4
        if value > score:
            best, score = app, value
    return (best, score) if score >= 0.6 else (None, score)


LAST_APP = {"name": "", "at": 0.0}


def remember_app(name):
    LOCAL.last_app = name
    LAST_APP.update(name=name, at=time.time())


FRONT_EXES = {"notepad.exe": "notepad", "winword.exe": "word", "excel.exe": "excel", "powerpnt.exe": "powerpoint",
              "code.exe": "vs code", "acrord32.exe": "pdf", "acrobat.exe": "pdf"}


def front_app():
    """The app in the user's front window (other than Zoe), mapped to a short name, or ""."""
    if os.name != "nt":
        return ""
    try:
        for hwnd, title, exe, klass in visible_windows():
            if klass in ("Shell_TrayWnd", "Progman", "WorkerW") or not title.strip():
                continue
            return FRONT_EXES.get(exe.lower(), "")
    except Exception:
        log_error()
    return ""


def context_app():
    """App the next request most likely refers to: one Zoe just opened, else the one in front."""
    return recent_app() or front_app()


def recent_app():
    """App opened a moment ago (within 3 minutes) — the next request is probably something inside it."""
    return LAST_APP["name"] if time.time() - LAST_APP["at"] < 180 else ""


def launch_app(app):
    subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{app['id']}"], close_fds=True)


def failed(text):
    """This step didn't work: return the reply and remember, so a failed task is never "learned"."""
    LOCAL.failed = True
    return text


def do_open_app(text):
    site = find_in(EMAIL_RE.sub(" ", text), SITES)[1]
    code = browser_in(text)
    if code and os.name == "nt" and browser_exe(code):     # Browser: in the named profile (or with a site)
        if site:
            return do_open_website(text)
        return do_open_browser_profile(text)
    phrase = app_target(text)
    app, score = best_app(phrase)
    site_name = find_in(EMAIL_RE.sub(" ", text), SITES)[0]
    if site and app and site_name and not any(w in app["name"].lower() for w in DESKTOP_FIRST):
        app = None                                         # Instagram/Facebook etc.: in the browser (the login is there)
    name, command = find_in(text, APPS)
    if command and not (app and score >= 0.92 and app["name"].lower() != name):
        start(command)                                     # notepad, calculator, settings…
        remember_app(name)
        return T(f"{name} খুলে দিলাম।", f"Opened {name}.")
    if app:                                                # Any app installed on the PC (WhatsApp, Word, VS Code…)
        launch_app(app)
        remember_app(app["name"])
        return T(f"{app['name']} খুলে দিলাম।", f"Opened {app['name']}.")
    if site:                                               # "open maps": a website, not an app
        return do_open_website(text)
    if os.name == "nt" and phrase and time.time() - APP_INDEX["at"] > 60:
        app, score = best_app(phrase, load_app_index(force=True))   # It may have been installed just now
        if app:
            launch_app(app)
            return T(f"{app['name']} খুলে দিলাম।", f"Opened {app['name']}.")
    if phrase and (find_files(phrase.split()[:3], limit=1, seconds=3) or find_files_fuzzy(phrase.split()[:3], limit=1, seconds=3)):
        return do_open_file(text)                         # not an app, but a file by that name exists
    import difflib
    close = difflib.get_close_matches(phrase, [a["name"].lower() for a in load_app_index()], n=3, cutoff=0.6)
    hint = T(f" কাছাকাছি: {', '.join(close)}।", f" Closest: {', '.join(close)}.") if close else ""
    return failed(T(f"'{phrase or text}' নামে কোনো অ্যাপ এই পিসিতে পেলাম না।{hint}",
                    f"I couldn't find an app called '{phrase or text}' on this PC.{hint}"))


# ------------------------------------------------------------------
# Browser: "chrome e", "edge e" picks it; also which Chrome Gmail profile
# ------------------------------------------------------------------
BROWSERS = {   # code: (words that mean it, likely program paths, the profile's "User Data" folder)
    "chrome": (["chrome", "ক্রোম", "google chrome"], [r"Google\Chrome\Application\chrome.exe"], r"Google\Chrome\User Data"),
    "edge": (["edge", "এজ", "microsoft edge"], [r"Microsoft\Edge\Application\msedge.exe"], r"Microsoft\Edge\User Data"),
    "firefox": (["firefox", "ফায়ারফক্স"], [r"Mozilla Firefox\firefox.exe"], None),
    "brave": (["brave", "ব্রেভ"], [r"BraveSoftware\Brave-Browser\Application\brave.exe"], r"BraveSoftware\Brave-Browser\User Data"),
    "opera": (["opera", "অপেরা"], [r"Programs\Opera\opera.exe", r"Opera\opera.exe"], None),
}
BROWSER_NAMES = {"chrome": "Chrome", "edge": "Edge", "firefox": "Firefox", "brave": "Brave", "opera": "Opera"}
EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
LAST_LINK = {"url": "", "at": 0.0}


def browser_exe(code):
    roots = [os.environ.get(k, "") for k in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
    for root in roots:
        for tail in BROWSERS[code][1]:
            path = os.path.join(root, tail)
            if root and os.path.exists(path):
                return path
    return None


def browser_profiles(code):
    """Chrome/Edge/Brave profiles: [{dir, name, email}] (from the Local State file)."""
    data_dir = BROWSERS.get(code, (None, None, None))[2]
    if not data_dir:
        return []
    state = read_json(os.path.join(os.environ.get("LOCALAPPDATA", ""), data_dir, "Local State"), {})
    cache = (state.get("profile") or {}).get("info_cache") or {}
    return [{"dir": folder, "name": info.get("name") or folder, "email": (info.get("user_name") or "").lower()}
            for folder, info in cache.items()]


def browser_in(text):
    lower = text.lower()
    for code, (words, _, _) in BROWSERS.items():
        if any(re.search(rf"(?<![\w\u0980-\u09FF]){re.escape(w)}(?![a-z])", lower) for w in words):
            return code
    return None


SITE_BROWSERS_FILE = os.path.join(HERE, "site_browsers.json")   # Per-site browser, learned from where the user opens each site


def site_key(url):
    """https://www.youtube.com/results?x → youtube.com (youtu.be → youtube.com)"""
    host = urllib.parse.urlparse(url).netloc.lower().split(":")[0]
    for prefix in ("www.", "m.", "mobile."):
        host = host.removeprefix(prefix)
    return {"youtu.be": "youtube.com", "music.youtube.com": "youtube.com", "x.com": "twitter.com",
            "mail.google.com": "gmail", "web.whatsapp.com": "whatsapp"}.get(host, host)


def site_pref(url):
    key = site_key(url) if url else ""
    return read_json(SITE_BROWSERS_FILE, {}).get(key) if key else None


def remember_site_browser(url, code, profile=None):
    key = site_key(url)
    if not key or not code:
        return
    prefs = read_json(SITE_BROWSERS_FILE, {})
    entry = {"browser": code}
    if profile:
        entry["profile"] = profile["dir"]
    elif prefs.get(key, {}).get("browser") == code and prefs[key].get("profile"):
        entry["profile"] = prefs[key]["profile"]          # Same browser: keep the earlier profile
    if prefs.get(key) != entry:
        prefs[key] = entry
        write_json(SITE_BROWSERS_FILE, prefs)


def named_profile(code, text):
    """The profile named explicitly in the sentence (email or name), not the settings default."""
    profiles = browser_profiles(code)
    lower = text.lower()
    for p in profiles:
        email = EMAIL_RE.search(lower)
        if (email and p["email"] == email.group(0)) or (p["email"] and p["email"].split("@")[0] in lower) or \
                (len(p["name"]) > 2 and re.search(rf"(?<![\w\u0980-\u09FF]){re.escape(p['name'].lower())}(?![\w])", lower)):
            return p
    return None


def pick_profile(code, text, pref=None):
    """Email or profile name in the sentence; else the profile learned for this site; else the one chosen in settings."""
    profiles = browser_profiles(code)
    if not profiles:
        return None
    if pref and pref.get("browser") == code and pref.get("profile") and not named_profile(code, text):
        hit = next((p for p in profiles if p["dir"] == pref["profile"]), None)
        if hit:
            return hit
    lower = text.lower()
    email = EMAIL_RE.search(lower)
    if email:
        hit = next((p for p in profiles if p["email"] == email.group(0)), None)
        if hit:
            return hit
    for p in profiles:
        if p["email"] and p["email"].split("@")[0] in lower:
            return p
        if len(p["name"]) > 2 and re.search(rf"(?<![\w\u0980-\u09FF]){re.escape(p['name'].lower())}(?![\w])", lower):
            return p
    saved = setting("browser_profile")
    if saved and code == (setting("browser") or "chrome"):
        return next((p for p in profiles if p["dir"] == saved), None)
    return None


def open_link(url, text=""):
    """Open a link: in the named browser (else the settings choice, else Windows' default)."""
    LAST_LINK.update(url=url, at=time.time())
    if not url.startswith(("http://", "https://")):     # whatsapp://, tg:// — open the PC app, not the browser
        start(url)
        return ""
    named = browser_in(text)
    pref = site_pref(url) or {}
    code = named or pref.get("browser") or setting("browser") or ""
    exe = browser_exe(code) if code and os.name == "nt" else None
    if named and url:
        try:                                             # "edge e yt kholo" → from then on YouTube opens in Edge by itself
            remember_site_browser(url, named, named_profile(named, text) if exe else None)
        except OSError:
            log_error()
    if not exe:
        if url.startswith(("http://", "https://")):
            webbrowser.open(url)
        else:
            start(url)
        return ""
    args = [exe]
    profile = pick_profile(code, text, pref)
    if profile:
        args.append(f"--profile-directory={profile['dir']}")
    if url:
        args.append(url)
    subprocess.Popen(args, close_fds=True)
    where = BROWSER_NAMES[code] + (f" · {profile['email'] or profile['name']}" if profile else "")
    return where


def opened_in(where):
    return T(f" ({where}-এ)", f" (in {where})") if where else ""


BROWSER_ONLY_RE = re.compile(r"^\s*(?:(?:open\s+)?(?:it|ota|eta|এটা|ওটা)?\s*(?:on|in)\s+)?(?P<b>chrome|edge|firefox|brave|opera|ক্রোম|এজ)"
                             r"(?:\s+(?:e|te|diye|দিয়ে|এ|তে))?(?:\s+(?:kholo|khulo|open\s*koro|খোলো))?\s*[.!]?\s*$", re.I)


def reopen_in_browser(step):
    """"on chrome" / "chrome e kholo": reopen the site just opened in that browser."""
    if not BROWSER_ONLY_RE.match(step) or not LAST_LINK["url"] or time.time() - LAST_LINK["at"] > 600:
        return None
    where = open_link(LAST_LINK["url"], step)
    return T(f"আবার খুললাম{opened_in(where)}: {LAST_LINK['url']}", f"Opened it again{opened_in(where)}: {LAST_LINK['url']}")


def do_open_browser_profile(text):
    """"go to chrome of x@gmail.com": open the browser in that profile (when no site is named)."""
    code = browser_in(text) or setting("browser") or "chrome"
    where = open_link("", text) if browser_exe(code) else ""
    return T(f"{where or BROWSER_NAMES.get(code, code)} খুললাম।", f"Opened {where or BROWSER_NAMES.get(code, code)}.")


def do_open_website(text):
    plain = EMAIL_RE.sub(" ", text)
    domain = re.search(r"[\w-]+\.(?:com|net|org|io|bd|edu|gov|ai|app|dev|me|tv)(?:\.\w+)?(?:/\S*)?", plain)
    if domain:
        where = open_link("https://" + domain.group(0), text)
        return T(f"{domain.group(0)} খুলে দিলাম{opened_in(where)}।", f"Opened {domain.group(0)}{opened_in(where)}.")
    name, url = find_in(plain, SITES)
    if not url:
        if browser_in(text) or EMAIL_RE.search(text):          # "go to chrome of x@gmail.com"
            return do_open_browser_profile(text)
        return failed(T("কোন ওয়েবসাইট খুলবো বুঝিনি।", "Which website should I open?"))
    where = open_link(url, text)
    return T(f"{name} খুলে দিলাম{opened_in(where)}।", f"Opened {name}{opened_in(where)}.")


def without_browser(text):
    """Drop "on chrome", "chrome e" and emails from search text."""
    text = EMAIL_RE.sub(" ", text)
    return re.sub(r"(?:\b(?:on|in|with|using|from)\s+)?(?<![\w\u0980-\u09FF])(?:google\s+chrome|chrome|edge|firefox|brave|opera|ক্রোম|এজ)"
                  r"(?:\s+(?:e|te|diye|দিয়ে|এ|তে))?(?![\w\u0980-\u09FF])", " ", text, flags=re.I).strip()


def do_google_search(text):
    query = leftover(without_browser(text))
    if not query:
        return T("কী সার্চ করবো বলুন।", "What should I search for?")
    where = open_link("https://www.google.com/search?q=" + urllib.parse.quote(query), text)
    return T(f"গুগলে '{query}' সার্চ করলাম{opened_in(where)}।", f"Searched Google for '{query}'{opened_in(where)}.")


def do_youtube_play(text):
    text = re.sub(r"[.!?।,]+(?=\s|$)", " ", text).strip()
    query = re.sub(r"\s+(?:er|এর)$", "", leftover(without_browser(text)))
    query = re.sub(r"^(?:(?:khulo|kholo|khol|open|খোলো|খুলো|koro|kro|ta|টা)\s*)+$", "", query, flags=re.I).strip()
    wants_play = re.search(r"play|chalao|chalaw|bajao|gan|gaan|song|music|চালাও|বাজাও|গান", text, re.I)
    if not query and not wants_play:                      # "yt khulo" = just open YouTube, don't play anything
        where = open_link("https://www.youtube.com", text)
        return T(f"YouTube খুলে দিলাম{opened_in(where)}।", f"Opened YouTube{opened_in(where)}.")
    query = query or favorite_youtube_query() or "music"  # "gan chalao": with nothing named, play the favorite
    just_search = re.search(r"search|khojo|khuje|খোঁজো|খুঁজে|results|list|গুলো দেখাও|dekhao", text, re.I) and not wants_play
    video = None if just_search else youtube_top_video(query)
    if video:                                             # "play X" = play the top video directly
        vid, title = video
        where = open_link(f"https://www.youtube.com/watch?v={vid}", text)
        shown = f" — {title}" if title else ""
        return T(f"ইউটিউবে চালাচ্ছি ▶ '{query}'{shown}{opened_in(where)}।", f"Playing '{query}' on YouTube ▶{shown}{opened_in(where)}.")
    where = open_link("https://www.youtube.com/results?search_query=" + urllib.parse.quote(query), text)
    return T(f"ইউটিউবে '{query}' খুঁজে দিলাম{opened_in(where)}, পছন্দেরটায় ক্লিক করুন।",
             f"Found '{query}' on YouTube{opened_in(where)}, click the one you like.")


def youtube_top_video(query):
    """The first real video on YouTube (no ads, Shorts or playlists): (id, title) or None."""
    try:
        request = urllib.request.Request(
            "https://www.youtube.com/results?search_query=" + urllib.parse.quote(query) + "&hl=en",
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                                   "Chrome/120.0 Safari/537.36", "Accept-Language": "en-US,en;q=0.8",
                     "Cookie": "CONSENT=YES+1; SOCS=CAI"})
        with urllib.request.urlopen(request, timeout=8) as response:
            page = response.read(3_000_000).decode("utf-8", "replace")
    except Exception:
        return None
    return parse_youtube_results(page)


def parse_youtube_results(page):
    for match in re.finditer(r'"videoRenderer":\{"videoId":"([\w-]{11})"', page):
        chunk = page[match.end():match.end() + 4000]
        title = re.search(r'"title":\{"runs":\[\{"text":"((?:[^"\\]|\\.)*)"', chunk)
        try:
            name = json.loads(f'"{title.group(1)}"') if title else ""
        except ValueError:
            name = ""
        return match.group(1), name[:90]
    match = re.search(r'/watch\?v=([\w-]{11})', page)
    return (match.group(1), "") if match else None


# ------------------------------------------------------------------
# Closing an app or site: only what was named, never Zoe's own window
# ------------------------------------------------------------------
CLOSE_WORDS = set("""close bondho bondo bnd off kete kato kat koro kor করো কর দাও dao daw বন্ধ কেটে exit quit stop
the ta ti টা টি please plz ekhon এখন app অ্যাপ window উইন্ডো tab ট্যাব""".split())
BROWSER_EXES = {"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "opera_gx.exe", "vivaldi.exe"}
CLOSABLE = {   # name: (words that mean it, program names, text in the window title)
    "Notepad": (["notepad", "নোটপ্যাড"], ["notepad.exe"], ["notepad"]),
    "Calculator": (["calculator", "calc", "ক্যালকুলেটর"], ["calculatorapp.exe", "calc.exe"], ["calculator"]),
    "Paint": (["paint", "পেইন্ট"], ["mspaint.exe"], ["paint"]),
    "File Explorer": (["explorer", "file", "ফাইল", "folder", "ফোল্ডার"], ["explorer.exe"], []),
    "Chrome": (["chrome", "ক্রোম"], ["chrome.exe"], []),
    "Edge": (["edge", "এজ"], ["msedge.exe"], []),
    "Firefox": (["firefox"], ["firefox.exe"], []),
    "WhatsApp": (["whatsapp", "হোয়াটসঅ্যাপ", "wa"], ["whatsapp.exe", "whatsapp.root.exe"], ["whatsapp"]),
    "Word": (["word", "ওয়ার্ড"], ["winword.exe"], []),
    "Excel": (["excel", "এক্সেল"], ["excel.exe"], []),
    "PowerPoint": (["powerpoint", "ppt"], ["powerpnt.exe"], []),
    "VLC": (["vlc"], ["vlc.exe"], []),
    "Spotify": (["spotify"], ["spotify.exe"], []),
    "Telegram": (["telegram", "টেলিগ্রাম"], ["telegram.exe"], []),
    "Settings": (["setting", "সেটিং"], ["systemsettings.exe"], ["settings"]),
}


def visible_windows():
    """Open windows, topmost first: (hwnd, title, program, class)."""
    import ctypes.wintypes as wt
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    found = []

    def program(hwnd):
        pid = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        handle = kernel32.OpenProcess(0x1000, False, pid.value)          # Permission to read names only
        if not handle:
            return ""
        try:
            size = wt.DWORD(1024)
            buffer = ctypes.create_unicode_buffer(1024)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
                return os.path.basename(buffer.value).lower()
            return ""
        finally:
            kernel32.CloseHandle(handle)

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def each(hwnd, _):
        if user32.IsWindowVisible(hwnd) and not user32.GetWindow(hwnd, 4):    # Real top-level window without an owner
            length = user32.GetWindowTextLengthW(hwnd)
            if length:
                title = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, title, length + 1)
                klass = ctypes.create_unicode_buffer(256)
                user32.GetClassNameW(hwnd, klass, 256)
                found.append((hwnd, title.value, program(hwnd), klass.value))
        return True

    user32.EnumWindows(each, 0)
    zoe_title = name().lower()
    return [w for w in found if w[1].strip().lower() != zoe_title and w[3] not in ("Progman", "WorkerW", "Shell_TrayWnd")]


def close_browser_tab(hwnd, label):
    """Bring that browser window forward and press Ctrl+W only if the front tab really is that site."""
    user32 = ctypes.windll.user32
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)
    user32.keybd_event(0x12, 0, 0, 0)                       # Holding Alt lets Windows bring a window to the front
    user32.SetForegroundWindow(hwnd)
    user32.keybd_event(0x12, 0, 2, 0)
    time.sleep(0.35)
    if user32.GetForegroundWindow() != hwnd:
        return False
    length = user32.GetWindowTextLengthW(hwnd)
    title = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, title, length + 1)
    if label.lower() not in title.value.lower():
        return False
    user32.keybd_event(0x11, 0, 0, 0)
    user32.keybd_event(0x57, 0, 0, 0)
    user32.keybd_event(0x57, 0, 2, 0)
    user32.keybd_event(0x11, 0, 2, 0)
    return True


def do_close_app(text):
    words = [w for w in WORD_RE.findall(text.lower()) if w not in CLOSE_WORDS]
    target = " ".join(words)
    if "wifi" in words or "ওয়াইফাই" in words:
        return do_wifi_off(text)
    if "bluetooth" in words or "ব্লুটুথ" in words:
        return do_bluetooth_off(text)
    if target and set(words) <= {"pc", "computer", "laptop", "kompiuter", "পিসি", "কম্পিউটার", "ল্যাপটপ", "system"}:
        return T("পুরো কম্পিউটার বন্ধ করতে চাইলে বলুন \"shutdown koro\"। তখন আগে নিশ্চিত হয়ে তবেই বন্ধ করবো।",
                 "To turn off the whole computer, say \"shut down\". I'll ask you first before doing it.")
    if not target:
        return T("কোনটা বন্ধ করবো বলুন, যেমন \"youtube bondho koro\" বা \"notepad close koro\"।",
                 "Tell me what to close, like \"close youtube\" or \"close notepad\".")
    windows = visible_windows()
    user32 = ctypes.windll.user32
    site = next((label for label, (keys, _) in SITES.items() if any(k in words or (len(k) > 3 and k in target) for k in keys)), None)
    if site:                                             # Site: only that tab, not the whole browser
        closed = 0
        for hwnd, title, exe, _ in windows:
            if site.lower() in title.lower():
                if exe in BROWSER_EXES:
                    closed += close_browser_tab(hwnd, site)
                else:
                    user32.PostMessageW(hwnd, 0x0010, 0, 0)
                    closed += 1
        if closed:
            return T(f"{site} বন্ধ করলাম।", f"Closed {site}.")
        return failed(T(f"খোলা {site} পেলাম না। ব্রাউজারে {site} ট্যাবটা সামনে থাকলে তবেই সেটা বন্ধ করতে পারি।",
                 f"I couldn't find {site} open. I can close it when the {site} tab is the one showing in the browser."))
    app = next((label for label, (keys, _, _) in CLOSABLE.items()
                if any(k in words or (len(k) > 3 and k in target) for k in keys)), None)
    if app:
        _, exes, titles = CLOSABLE[app]
        matches = [w for w in windows if w[2] in exes or any(t in w[1].lower() for t in titles)]
        if app == "File Explorer":
            matches = [w for w in matches if w[3] == "CabinetWClass"]       # Only folder windows, not the desktop
    else:                                                # Find by name: in the title or the program name
        app = app_target(target) or target                # "ভিএস কোড" → "visual studio code"
        keys = [w for w in app.split() if len(w) >= 3]
        matches = [w for w in windows if keys and all(k in (w[1] + " " + w[2]).lower() for k in keys)]
    for hwnd, *_ in matches:
        user32.PostMessageW(hwnd, 0x0010, 0, 0)          # Close normally: if there's unsaved work, the app asks by itself
    if matches:
        return T(f"{app} বন্ধ করলাম।", f"Closed {app}.")
    return failed(T(f"খোলা '{app}' পেলাম না।", f"I couldn't find '{app}' open."))


# ------------------------------------------------------------------
# More PC actions: media, brightness, Wi-Fi/Bluetooth, file search, typing, windows, clipboard
# ------------------------------------------------------------------
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def powershell(script, timeout=25):
    """Run Windows PowerShell and return its output (UTF-8 so Bangla stays intact)."""
    script = "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n$ErrorActionPreference = 'Stop'\n" + script
    # Passing the script on the command line breaks its " characters ("At line:1 char:1"), so write it to a .ps1 file and run that
    import tempfile
    handle, path = tempfile.mkstemp(suffix=".ps1", prefix="zoe_")
    try:
        with os.fdopen(handle, "w", encoding="utf-8-sig") as f:
            f.write(script)
        done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", path],
                              capture_output=True, timeout=timeout, creationflags=NO_WINDOW)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    output = done.stdout.decode("utf-8", "replace").strip()
    if done.returncode != 0:
        lines = [l.strip() for l in done.stderr.decode("utf-8", "replace").splitlines() if l.strip()]
        useful = [l for l in lines if not l.startswith(("At ", "+ ", "+")) and "CategoryInfo" not in l and "FullyQualifiedErrorId" not in l]
        raise RuntimeError((useful or lines or ["PowerShell error"])[0][:300])
    return output


def tap_keys(*codes):
    """Press several keys together (e.g. Win + D)."""
    user32 = ctypes.windll.user32
    for code in codes:
        user32.keybd_event(code, 0, 0, 0)
    for code in reversed(codes):
        user32.keybd_event(code, 0, 2, 0)


def do_play_pause(text):
    press_media_key(0xB3)
    return T("গান/ভিডিও থামালাম বা আবার চালালাম।", "Paused or resumed the music/video.")


def do_next_track(text):
    press_media_key(0xB0)
    return T("পরেরটা চালালাম।", "Skipped to the next one.")


def do_previous_track(text):
    press_media_key(0xB1)
    return T("আগেরটা চালালাম।", "Went back to the previous one.")


def change_brightness(text, step):
    exact = re.search(r"(\d{1,3})", text.translate(BN_DIGITS))
    target = f"[Math]::Max(0, [Math]::Min(100, {int(exact.group(1))}))" if exact else \
        f"[Math]::Max(0, [Math]::Min(100, $now + ({step})))"
    script = ("$now = (Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness | Select-Object -First 1).CurrentBrightness; "
              f"$new = {target}; "
              "Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods | Select-Object -First 1 | "
              "Invoke-CimMethod -MethodName WmiSetBrightness -Arguments @{Timeout = 1; Brightness = [byte]$new} | Out-Null; $new")
    try:
        level = powershell(script)
    except Exception:
        return T("এই স্ক্রিনের উজ্জ্বলতা Windows থেকে বদলানো যায় না। আলাদা মনিটর হলে মনিটরের নিজের বাটন দিয়ে বদলাতে হবে।",
                 "Windows can't change this screen's brightness. On a separate monitor, use the monitor's own buttons.")
    return T(f"উজ্জ্বলতা এখন {bn(level)}%।", f"Brightness is now {level}%.")


def do_brightness_up(text):
    return change_brightness(text, 20)


def do_brightness_down(text):
    return change_brightness(text, -20)


RADIO_SCRIPT = r"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, $type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(-1) | Out-Null; $t.Result }
[Windows.Devices.Radios.Radio, Windows.System.Devices, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Radios.RadioAccessStatus, Windows.System.Devices, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Radios.RadioState, Windows.System.Devices, ContentType = WindowsRuntime] | Out-Null
Await ([Windows.Devices.Radios.Radio]::RequestAccessAsync()) ([Windows.Devices.Radios.RadioAccessStatus]) | Out-Null
$radios = Await ([Windows.Devices.Radios.Radio]::GetRadiosAsync()) ([System.Collections.Generic.IReadOnlyList[Windows.Devices.Radios.Radio]])
$radio = $radios | Where-Object { $_.Kind -eq '__KIND__' } | Select-Object -First 1
if (-not $radio) { 'none'; exit }
(Await ($radio.SetStateAsync('__STATE__')) ([Windows.Devices.Radios.RadioAccessStatus])).ToString()
"""


def switch_radio(kind, on):
    label = "Wi-Fi" if kind == "WiFi" else "Bluetooth"
    settings_page = "ms-settings:network-wifi" if kind == "WiFi" else "ms-settings:bluetooth"
    try:
        result = powershell(RADIO_SCRIPT.replace("__KIND__", kind).replace("__STATE__", "On" if on else "Off"), timeout=30)
    except Exception:
        result = "error"
    if result == "Allowed":
        return T(f"{label} {'চালু' if on else 'বন্ধ'} করলাম।", f"Turned {label} {'on' if on else 'off'}.")
    if result == "none":
        return T(f"এই পিসিতে {label} পেলাম না।", f"I couldn't find {label} on this PC.")
    start(settings_page)                                 # If it can't be done directly, open Settings
    return T(f"{label} নিজে বদলাতে পারিনি, তাই সেটিংস খুলে দিলাম। সেখান থেকে চালু/বন্ধ করুন।",
             f"I couldn't switch {label} myself, so I opened its settings for you.")


def do_wifi_on(text):
    return switch_radio("WiFi", True)


def do_wifi_off(text):
    return switch_radio("WiFi", False)


def do_bluetooth_on(text):
    return switch_radio("Bluetooth", True)


def do_bluetooth_off(text):
    return switch_radio("Bluetooth", False)


FILE_WORDS = set("""file files ফাইল ফাইলটা ফাইলটি khujo khuje khojo khujo খুঁজে খোঁজো খুঁজো dao দাও find search look for my
the a named called amar আমার ta টা ti টি kothay কোথায় ache আছে er এর open kholo খোলো please document""".split())
SKIP_DIRS = {"appdata", "node_modules", "$recycle.bin", "windows", "program files", "program files (x86)", "__pycache__"}


def find_files(words, limit=5, seconds=6.0):
    home = os.path.expanduser("~")
    roots = []
    for folder in ("Desktop", "Documents", "Downloads", "Pictures", "Videos", "Music"):
        path = user_folder(folder)
        if os.path.isdir(path) and path not in roots:
            roots.append(path)
    if os.path.isdir(os.path.join(home, "OneDrive")):
        roots.append(os.path.join(home, "OneDrive"))
    stop_at = time.monotonic() + seconds
    found = []
    for root in roots:
        for folder, dirs, files in os.walk(root):
            if time.monotonic() > stop_at:
                break
            depth = folder[len(root):].count(os.sep)
            dirs[:] = [] if depth >= 6 else [d for d in dirs if not d.startswith(".") and d.lower() not in SKIP_DIRS]
            for filename in files:
                lower = filename.lower()
                hits = sum(1 for w in words if w in lower)
                if hits == len(words):
                    path = os.path.join(folder, filename)
                    try:
                        found.append((hits, os.path.getmtime(path), path))
                    except OSError:
                        pass
    found.sort(key=lambda item: (-item[0], -item[1]))
    unique = []
    for _, _, path in found:
        if path not in unique:
            unique.append(path)
    return unique[:limit]


def do_find_file(text):
    words = [w for w in WORD_RE.findall(text.lower()) if w not in FILE_WORDS and len(w) > 1]
    if not words:
        return failed(T("কোন ফাইল খুঁজবো? নামের একটা অংশ বলুন, যেমন \"resume file ta khujo\"।",
                 "Which file? Tell me part of its name, like \"find my resume file\"."))
    paths = find_files(words)
    if not paths:
        return failed(T(f"'{' '.join(words)}' নামের কোনো ফাইল পেলাম না (ডেস্কটপ, ডকুমেন্টস, ডাউনলোডস, ছবি, ভিডিও, গান আর OneDrive-এ খুঁজেছি)।",
                 f"No file named '{' '.join(words)}' in Desktop, Documents, Downloads, Pictures, Videos, Music or OneDrive."))
    subprocess.Popen(["explorer", "/select,", paths[0]])             # Show the first one in its folder
    listing = "\n".join(f"• {p}" for p in paths)
    return T(f"{bn(len(paths))}টা পেলাম, প্রথমটা ফোল্ডারে দেখালাম:\n{listing}",
             f"Found {len(paths)}; showing the first one in its folder:\n{listing}")


def other_window():
    """Topmost real window other than Zoe (the user's last working window)."""
    for hwnd, title, exe, klass in visible_windows():
        if klass not in ("Shell_TrayWnd", "Progman", "WorkerW") and title.strip():
            return hwnd, title
    return None, None


def bring_forward(hwnd):
    user32 = ctypes.windll.user32
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)
    user32.keybd_event(0x12, 0, 0, 0)
    user32.SetForegroundWindow(hwnd)
    user32.keybd_event(0x12, 0, 2, 0)
    time.sleep(0.4)
    return user32.GetForegroundWindow() == hwnd


TYPE_WORDS = (r"^(?:please\s+|plz\s+)?(?:eta\s+|এটা\s+|this\s+)?(?:type|টাইপ|write|likho|lekho|likhe|লেখো|লিখো|লিখে)\s*"
              r"(?:koro|kore\s+dao|kor|dao|করো|করে\s+দাও|দাও|this|it|down)?\s*[:\-–]?\s*")
SEND_BEFORE = r"^(?:please\s+)?(?:likhe\s+pathiye\s+dao|লিখে\s+পাঠিয়ে\s+দাও|write\s+and\s+send|type\s+and\s+send)\s*[:\-–]?\s+"
TYPE_AFTER = (r"\s+(?:type\s*(?:koro|kore\s+dao)?|likhe\s+dao|likho|lekho|টাইপ\s+করো|লিখে\s+দাও|লেখো|লিখো)\s*$")   # "hello likhe dao"
SEND_AFTER = (r"[\s,]+(?:and\s+|ar\s+|then\s+|tarpor\s+|আর\s+|তারপর\s+)?(?:send(?:\s+it|\s+koro|\s+kore\s+dao|\s+the\s+message)?|"
              r"pathao|pathiye\s+dao|পাঠাও|পাঠিয়ে\s+দাও|press\s+enter|enter\s+(?:dao|chapo))\s*[.!]?\s*$")   # "... and send it"


def original_words(step):
    """The message's original text (with upper/lower case kept), so typing is exact."""
    full = getattr(LOCAL, "full_text", "") or step
    index = full.lower().find(step)
    return full[index:index + len(step)] if index >= 0 else step


def type_unicode(text):
    """Send text in any language as if typed on the keyboard."""
    import ctypes.wintypes as wt

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD), ("time", wt.DWORD),
                    ("dwExtraInfo", ctypes.c_size_t)]

    class INPUT(ctypes.Structure):
        class _U(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT), ("padding", ctypes.c_ubyte * 32)]
        _anonymous_ = ("u",)
        _fields_ = [("type", wt.DWORD), ("u", _U)]

    send = ctypes.windll.user32.SendInput
    for char in text:
        if char == "\n":
            tap_keys(0x0D)
            continue
        for unit in [int.from_bytes(char.encode("utf-16-le")[i:i + 2], "little") for i in range(0, len(char.encode("utf-16-le")), 2)]:
            for flags in (0x0004, 0x0004 | 0x0002):                       # KEYEVENTF_UNICODE, then release
                item = INPUT(type=1)
                item.ki = KEYBDINPUT(0, unit, flags, 0, 0)
                send(1, ctypes.byref(item), ctypes.sizeof(INPUT))
        time.sleep(0.004)


def do_type_text(text):
    words = original_words(text).strip()
    send = bool(re.search(SEND_AFTER, words, flags=re.IGNORECASE) or re.match(SEND_BEFORE, words, flags=re.IGNORECASE))
    words = re.sub(SEND_AFTER, "", words, flags=re.IGNORECASE)
    words = re.sub(SEND_BEFORE, "", words, flags=re.IGNORECASE)
    words = re.sub(TYPE_AFTER, "", words, flags=re.IGNORECASE)
    words = re.sub(TYPE_WORDS, "", words, flags=re.IGNORECASE).strip().strip('"“”')
    if not words:
        return T("কী টাইপ করবো? যেমন: type koro: Hello, how are you?", "What should I type? e.g. type this: Hello, how are you?")
    hwnd, title = other_window()
    if not hwnd or not bring_forward(hwnd):
        return failed(T("কোন উইন্ডোতে টাইপ করবো খুঁজে পেলাম না। যেখানে লিখতে চান সেটা একবার খুলে তারপর বলুন।",
                 "I couldn't find a window to type into. Open the place you want to type, then ask again."))
    type_unicode(words)
    if send:
        time.sleep(0.15)
        tap_keys(0x0D)
        return T(f"'{title}'-এ লিখে পাঠিয়ে দিলাম: {words}", f"Typed and sent in '{title}': {words}")
    return T(f"'{title}'-এ লিখলাম: {words}", f"Typed into '{title}': {words}")


def run_in_open_window(keys, what_bn, what_en):
    hwnd, title = other_window()
    if not hwnd or not bring_forward(hwnd):
        return failed(T("কোন জানালায় চালাবো খুঁজে পেলাম না। Colab-এর ট্যাবটা খুলে তারপর বলুন।",
                 "I couldn't find the window. Open the Colab tab, then ask again."))
    tap_keys(*keys)
    return T(f"'{title}'-এ {what_bn}।", f"{what_en} in '{title}'.")


def do_run_cell(text):
    return run_in_open_window((0x11, 0x0D), "সামনের সেলটা চালালাম (Ctrl+Enter)", "Ran the selected cell (Ctrl+Enter)")


def do_run_all_cells(text):
    return run_in_open_window((0x11, 0x78), "সব সেল চালালাম (Ctrl+F9)", "Ran all cells (Ctrl+F9)")


def do_send_enter(text):
    """Press Enter in the last window typed into (sends the message)."""
    hwnd, title = other_window()
    if not hwnd or not bring_forward(hwnd):
        return failed(T("কোথায় পাঠাবো খুঁজে পেলাম না। মেসেজের উইন্ডোটা খুলে তারপর বলুন।",
                 "I couldn't find where to send. Open the message window, then ask again."))
    tap_keys(0x0D)
    return T(f"'{title}'-এ পাঠিয়ে দিলাম (Enter চাপলাম)।", f"Sent in '{title}' (pressed Enter).")


def arrange_window(action):
    hwnd, title = other_window()
    if not hwnd:
        return None
    user32 = ctypes.windll.user32
    if action == "minimize":
        user32.ShowWindow(hwnd, 6)
    elif action == "maximize":
        user32.ShowWindow(hwnd, 3)
        bring_forward(hwnd)
    else:
        if not bring_forward(hwnd):
            return None
        user32.ShowWindow(hwnd, 9)
        tap_keys(0x5B, 0x25 if action == "left" else 0x27)          # Win + ← / →
    return title


def window_reply(action, bn_done, en_done):
    title = arrange_window(action)
    if not title:
        return failed(T("কোন উইন্ডো বলছেন খুঁজে পেলাম না।", "I couldn't find which window you mean."))
    return T(f"'{title}' {bn_done}।", f"{en_done} '{title}'.")


def do_window_minimize(text):
    return window_reply("minimize", "ছোট করলাম", "Minimized")


def do_window_maximize(text):
    return window_reply("maximize", "বড় করলাম", "Maximized")


def do_window_left(text):
    return window_reply("left", "বাম পাশে রাখলাম", "Moved to the left:")


def do_window_right(text):
    return window_reply("right", "ডান পাশে রাখলাম", "Moved to the right:")


def do_show_desktop(text):
    tap_keys(0x5B, 0x44)                                  # Win + D
    return T("সব উইন্ডো ছোট করে ডেস্কটপ দেখালাম। আবার বললে আগের মতো ফিরবে।",
             "Showing the desktop. Say it again to bring the windows back.")


def clipboard_text():
    return powershell("Get-Clipboard -Raw", timeout=10)


def do_read_clipboard(text):
    try:
        copied = clipboard_text()
    except Exception:
        copied = ""
    if not copied.strip():
        return failed(T("কপি করা কোনো লেখা নেই। আগে কিছু লেখা সিলেক্ট করে Ctrl+C চাপুন।",
                 "Nothing is copied. Select some text and press Ctrl+C first."))
    cut = copied if len(copied) <= 1500 else copied[:1500] + " …"
    return T("কপি করা লেখা:\n", "Copied text:\n") + cut


def do_translate_clipboard(text):
    try:
        copied = clipboard_text()
    except Exception:
        copied = ""
    if not copied.strip():
        return failed(T("কপি করা কোনো লেখা নেই। আগে কিছু লেখা সিলেক্ট করে Ctrl+C চাপুন।",
                 "Nothing is copied. Select some text and press Ctrl+C first."))
    if not gemini_key():
        return T("অনুবাদের জন্য Gemini key লাগে (সেটিংস → Zoe ও Gemini)।", "Translating needs a Gemini key (Settings → Zoe & Gemini).")
    lower = text.lower()
    if re.search(r"english|ইংরেজি|ingreji|engreji", lower):
        target = "English"
    elif re.search(r"bangla|bengali|বাংলা", lower):
        target = "Bangla (Bengali script)"
    else:                                                 # If not said: Bangla text → English, otherwise → Bangla
        bangla = sum(1 for c in copied if "\u0980" <= c <= "\u09FF")
        target = "English" if bangla > len(copied) / 4 else "Bangla (Bengali script)"
    answer = call_gemini(f"Translate the following text into {target}. Reply with only the translation.\n\n{copied[:6000]}")
    return T("অনুবাদ:\n", "Translation:\n") + answer.strip()


# ------------------------------------------------------------------
# Contacts: open a chat / send a message just by name (only on this PC, never shared)
# ------------------------------------------------------------------
CONTACTS_FILE = os.path.join(HERE, "contacts.json")
REWRITES_FILE = os.path.join(HERE, "rewrites.json")   # How Gemini cleaned up and understood a sentence (only on this PC, never shared)
PLATFORMS = {   # code: (words that mean it, display name, text in the window title)
    "instagram": (["instagram", "insta", "ig", "ইনস্টাগ্রাম", "ইনস্টা"], "Instagram", "instagram"),
    "messenger": (["messenger", "facebook", "fb", "ফেসবুক", "মেসেঞ্জার"], "Messenger", "messenger"),
    "whatsapp": (["whatsapp", "wa", "হোয়াটসঅ্যাপ"], "WhatsApp", "whatsapp"),
    "telegram": (["telegram", "tg", "টেলিগ্রাম"], "Telegram", "telegram"),
}
PLATFORM_WORDS = "|".join(sorted({w for words, _, _ in PLATFORMS.values() for w in words}, key=len, reverse=True))
CONTACT_SAVE_RE = re.compile(
    r"^\s*(?:mone\s+r[ae]kh\w*|remember(?:\s+that)?|save(?:\s+contact)?|মনে\s+রে?খো?\w*)?\s*(?P<name>[^\s'’].{0,40}?)"
    r"(?:'s|’s|\s+er|\s+এর|-er|-এর|এর)\s+(?P<platform>" + PLATFORM_WORDS + r")"
    r"(?:\s+(?:username|user\s*name|id|account|number|nombor|nambar|নম্বর|আইডি|ইউজারনেম))?"
    r"(?:\s+(?:is|holo|hocche|হলো|হচ্ছে))?\s*[=:]?\s*(?P<value>@?[\w.+\-]{2,40})\s*$", re.I)


def load_contacts():
    return read_json(CONTACTS_FILE, {})


def platform_in(text):
    lower = text.lower()
    for code, (words, _, _) in PLATFORMS.items():
        if any(re.search(rf"(?<![\w\u0980-\u09FF]){re.escape(w)}(?![a-z])", lower) for w in words):
            return code
    return None


def save_contact(name, platform, value):
    name = re.sub(r"\s+", " ", name).strip(" ,.")
    value = value.strip().lstrip("@")
    if platform == "whatsapp":
        digits = re.sub(r"\D", "", value.translate(BN_DIGITS))
        if digits.startswith("01") and len(digits) == 11:
            digits = "88" + digits                       # Bangladeshi numbers: 01… → 8801…
        value = digits
    with FILE_LOCK:
        contacts = load_contacts()
        entry = contacts.get(name.lower(), {"name": name})
        entry[platform] = value
        contacts[name.lower()] = entry
        write_json(CONTACTS_FILE, contacts)
    return name, value


def delete_contact(key):
    with FILE_LOCK:
        contacts = load_contacts()
        found = contacts.pop(key, None)
        write_json(CONTACTS_FILE, contacts)
    return found is not None


PHONE_SAVE_RE = re.compile(
    r"^\s*(?:mone\s+r[ae]kh\w*|remember(?:\s+that)?|save(?:\s+contact)?|মনে\s+রে?খো?\w*)?\s*(?P<name>[^\s'’].{0,40}?)"
    r"(?:'s|’s|\s+er|\s+এর|-er|-এর|এর)\s+(?:phone|mobile|fone|phn|ফোন|মোবাইল)?\s*(?:number|nombor|nambar|no\.?|নম্বর|নাম্বার)?"
    r"(?:\s+(?:is|holo|hocche|হলো|হচ্ছে))?\s*[=:]?\s*(?P<value>\+?[\d০-৯][\d০-৯\s-]{6,18}[\d০-৯])\s*$", re.I)


def contact_command(full_text):
    """"mone rekho Shin er instagram shin.k" → save as a contact."""
    number = PHONE_SAVE_RE.match(full_text.strip())
    if number and not PERSONAL_RE.fullmatch(number.group("name").strip()) and \
            not platform_in(full_text):
        digits = re.sub(r"\D", "", number.group("value").translate(BN_DIGITS))
        if digits.startswith("01") and len(digits) == 11:
            digits = "88" + digits
        name, value = save_contact(number.group("name"), "phone", digits)
        return T(f"মনে রাখলাম: {name}-এর ফোন নম্বর → +{value} 🔒\nএখন ফোনের Zoe-কে বলুন: \"{name} ke call dao\"",
                 f"Saved: {name}'s phone number → +{value} 🔒\nNow tell Zoe on your phone: \"call {name}\"")
    match = CONTACT_SAVE_RE.match(full_text.strip())
    if not match or PERSONAL_RE.fullmatch(match.group("name").strip()):
        return None
    platform = platform_in(match.group("platform"))
    name, value = save_contact(match.group("name"), platform, match.group("value"))
    label = PLATFORMS[platform][1]
    return T(f"মনে রাখলাম: {name}-এর {label} → {value} 🔒\nএখন বলুন: \"{name} er chat kholo\" বা \"{name} ke message dao: hi\"",
             f"Saved: {name}'s {label} → {value} 🔒\nNow say: \"open {name}'s chat\" or \"message {name}: hi\"")


def find_contact(text):
    lower = text.lower()
    best = None
    for key, entry in load_contacts().items():
        if re.search(rf"(?<![\w\u0980-\u09FF]){re.escape(key)}", lower):
            if not best or len(key) > len(best[0]):
                best = (key, entry)
    return best


def contact_link(entry, platform, message=None):
    value = entry[platform]
    if platform == "whatsapp" and os.name == "nt" and not best_app("whatsapp")[0]:   # No desktop app: WhatsApp Web
        return f"https://web.whatsapp.com/send?phone={value}" + (f"&text={urllib.parse.quote(message)}" if message else "")
    if platform == "instagram":
        return f"https://ig.me/m/{value}"
    if platform == "messenger":
        return f"https://m.me/{value}"
    if platform == "telegram":
        return f"tg://resolve?domain={value}"
    return f"whatsapp://send?phone={value}" + (f"&text={urllib.parse.quote(message)}" if message else "")


def pick_platform(text, entry):
    wanted = platform_in(text)
    if wanted and wanted in entry:
        return wanted, None
    known = [p for p in PLATFORMS if p in entry]
    if wanted and wanted not in entry:
        return None, wanted
    return (known[0] if known else None), None


def unknown_contact_reply(text):
    platform = platform_in(text) or "instagram"
    label = PLATFORMS[platform][1]
    LOCAL.failed = True
    return T(f"এই মানুষটাকে এখনো চিনি না। একবার শিখিয়ে দিন, যেমন:\n\"mone rekho Shin er {platform} shin.k\"\n"
             f"(WhatsApp হলে নম্বর: \"mone rekho Shin er whatsapp 017…\")। সেটিংস → দক্ষতা ও রুটিন → পরিচিতজন থেকেও যোগ করা যায়।",
             f"I don't know this person yet. Teach me once, e.g.:\n\"remember Shin's {platform} shin.k\"\n"
             f"(for WhatsApp use the number). You can also add them in Settings → Skills & routines → Contacts.")


def wait_for_window(word, seconds=15.0):
    """Wait until the newly opened chat window appears."""
    stop_at = time.monotonic() + seconds
    while time.monotonic() < stop_at:
        for hwnd, title, exe, _ in visible_windows():
            if word in title.lower():
                return hwnd, title
        time.sleep(0.5)
    return None, None


def by_name_platform(text):
    """App that can be searched by name: the one named, otherwise WhatsApp (if installed)."""
    wanted = platform_in(text)
    if wanted in ("whatsapp", "telegram"):
        return wanted
    if not wanted and os.name == "nt" and best_app("whatsapp")[0]:
        return "whatsapp"
    return None


def do_open_chat(text):
    found = find_contact(text)
    if not found:
        name, platform = chat_name_in(text), by_name_platform(text)
        if name and platform:                              # Number unknown: search the app by name and open
            return chat_by_name(name, platform)
        if find_in(EMAIL_RE.sub(" ", text), SITES)[1]:     # "open instagram": the site, not someone's chat
            return do_open_website(text)
        return unknown_contact_reply(text)
    key, entry = found
    platform, missing = pick_platform(text, entry)
    if platform == "whatsapp" and not entry.get("whatsapp"):
        return chat_by_name(entry["name"], "whatsapp")
    if missing:
        return failed(T(f"{entry['name']}-এর {PLATFORMS[missing][1]} জানা নেই। বলুন: \"mone rekho {entry['name']} er {missing} …\"",
                 f"I don't know {entry['name']}'s {PLATFORMS[missing][1]}. Say: \"remember {entry['name']}'s {missing} …\""))
    if not platform:
        return unknown_contact_reply(text)
    where = open_link(contact_link(entry, platform), text)
    return T(f"{entry['name']}-এর {PLATFORMS[platform][1]} চ্যাট খুললাম{opened_in(where)}।",
             f"Opened {entry['name']}'s {PLATFORMS[platform][1]} chat{opened_in(where)}.")


MESSAGE_EDGE = set("""message msg messages text send sms dm pathao pathiye pathay likho likhe lekho bolo bole janao janiye dao diye
de to on in via over the a e te ke k ta tell saying say please plz ekta একটা মেসেজ পাঠাও পাঠিয়ে লিখে লেখো বলো জানাও দাও কে
তে এ টা""".split())


def message_text(original, entry):
    """Only the text to send from the original sentence (case kept)."""
    if ":" in original:
        return original.split(":", 1)[1].strip()
    said = re.split(r"\b(?:saying|that|je)\b|যে", original, maxsplit=1, flags=re.I)
    if len(said) == 2 and said[1].strip():
        return said[1].strip()
    words = re.sub(rf"(?<![\w\u0980-\u09FF]){re.escape(entry['name'])}(?:'s|কে|কেও|কে)?", " ", original, flags=re.I).split()
    platform_words = {w for ws, _, _ in PLATFORMS.values() for w in ws}
    edge = MESSAGE_EDGE | platform_words
    while words and words[0].lower().strip(",.") in edge:
        words.pop(0)
    while words and words[-1].lower().strip(",.") in edge:
        words.pop()
    return " ".join(words).strip()


def do_message_person(text):
    found = find_contact(text)
    if not found:
        name, platform = chat_name_in(text), by_name_platform(text)
        if name and platform:                              # Number unknown: search by name, verify, and only then send
            message = message_text(original_words(text), {"name": name})
            if not message:
                return T(f"{name}-কে কী লিখবো? যেমন: \"{name} ke message dao: hi\"",
                         f"What should I write to {name}? e.g. \"message {name}: hi\"")
            return chat_by_name(name, platform, message)
        if find_in(EMAIL_RE.sub(" ", text), SITES)[1] and not re.search(r"message|msg|text|pathao|likho|মেসেজ|পাঠাও", text):
            return do_open_website(text)
        return unknown_contact_reply(text)
    key, entry = found
    platform, missing = pick_platform(text, entry)
    if missing or not platform:
        return do_open_chat(text)
    message = message_text(original_words(text), entry)
    if not message:
        return T(f"{entry['name']}-কে কী লিখবো? যেমন: \"{entry['name']} ke message dao: hi\"",
                 f"What should I write to {entry['name']}? e.g. \"message {entry['name']}: hi\"")
    label, title_word = PLATFORMS[platform][1], PLATFORMS[platform][2]
    open_link(contact_link(entry, platform, message), text)
    hwnd, title = wait_for_window(title_word)
    if not hwnd or not bring_forward(hwnd):
        return failed(T(f"{label} খুলেছি, কিন্তু চ্যাটের উইন্ডো সময়মতো আসেনি। লেখাটা নিজে পাঠিয়ে দিন: {message}",
                 f"I opened {label}, but the chat window didn't come up in time. Please send it yourself: {message}"))
    time.sleep(3.0 if platform != "whatsapp" else 2.0)    # Time for the page to fully load
    if platform != "whatsapp":                            # WhatsApp gets the text pre-filled
        type_unicode(message)
        time.sleep(0.3)
    tap_keys(0x0D)
    return T(f"{entry['name']}-কে {label}-এ পাঠালাম: {message}", f"Sent to {entry['name']} on {label}: {message}")


def do_volume_up(text):
    press_media_key(0xAF, 5)
    return T("ভলিউম বাড়ালাম।", "Volume up.")


def do_volume_down(text):
    press_media_key(0xAE, 5)
    return T("ভলিউম কমালাম।", "Volume down.")


def do_mute(text):
    press_media_key(0xAD)
    return T("মিউট/আনমিউট করলাম।", "Toggled mute.")


def do_screenshot(text):
    folder = os.path.join(user_folder("Pictures"), "AI Screenshots")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, datetime.datetime.now().strftime("ss_%Y%m%d_%H%M%S.png"))
    try:
        from PIL import ImageGrab
        ImageGrab.grab(all_screens=True).save(path)
        return T(f"স্ক্রিনশট সেভ হয়েছে: {path}", f"Screenshot saved: {path}")
    except ImportError:
        start("ms-screenclip:")
        return T("Snipping Tool খুলে দিলাম (Pillow ইনস্টল থাকলে নিজেই সেভ করতাম)।", "Opened Snipping Tool (install Pillow to save automatically).")


def do_shutdown(text):
    subprocess.Popen(["shutdown", "/s", "/t", "30"])
    return T("৩০ সেকেন্ড পর কম্পিউটার বন্ধ হবে। বাতিল করতে Terminal-এ লিখুন: shutdown /a", "Shutting down in 30 seconds. To cancel, type in Terminal: shutdown /a")


def do_restart(text):
    subprocess.Popen(["shutdown", "/r", "/t", "30"])
    return T("৩০ সেকেন্ড পর রিস্টার্ট হবে। বাতিল করতে Terminal-এ লিখুন: shutdown /a", "Restarting in 30 seconds. To cancel, type in Terminal: shutdown /a")


def do_lock(text):
    ctypes.windll.user32.LockWorkStation()
    return T("কম্পিউটার লক করলাম।", "Computer locked.")


def do_tell_time(text):
    now = datetime.datetime.now()
    hour = now.hour % 12 or 12
    h = now.hour
    part = "রাত" if h < 4 or h >= 20 else "ভোর" if h < 6 else "সকাল" if h < 12 else "দুপুর" if h < 15 else "বিকেল" if h < 18 else "সন্ধ্যা"
    return T(f"এখন {part} {bn(hour)}টা {bn(f'{now.minute:02d}')} মিনিট।", f"It's {now:%I:%M %p}.")


def do_tell_date(text):
    now = datetime.datetime.now()
    return T(f"আজ {DAYS_BN[now.weekday()]}, {bn(now.day)} {MONTHS_BN[now.month - 1]} {bn(now.year)}।", f"Today is {now:%A, %d %B %Y}.")


REMINDER_WORDS = set("""por পর mone koriye kore dio diyo মনে করিয়ে দিও দিবে করাবে remind me in set a timer for
    alarm dao দাও er এর টাইমার অ্যালার্ম koro করো to minute minutes min mins minit মিনিট ghonta ghanta hour hours
    ঘণ্টা ঘন্টা second seconds sec secs সেকেন্ড""".split())


def do_set_reminder(text):
    clean = text.translate(BN_DIGITS)
    match = re.search(r"(\d+)\s*(minutes|minute|minit|mins|min|মিনিট|ghonta|ghanta|hours|hour|ঘণ্টা|ঘন্টা|seconds|second|secs|sec|সেকেন্ড)?", clean)
    if not match:
        return T("কত সময় পর মনে করাবো বলুন, যেমন: 10 minute por mone koriye dio", "When should I remind you? e.g. remind me in 10 minutes")
    amount = int(match.group(1))
    unit = match.group(2) or "min"
    if unit.startswith(("ghon", "ghan", "hour", "ঘণ্", "ঘন্")):
        seconds, unit_bn = amount * 3600, "ঘণ্টা"
    elif unit.startswith(("sec", "সেক")):
        seconds, unit_bn = amount, "সেকেন্ড"
    else:
        seconds, unit_bn = amount * 60, "মিনিট"

    rest = clean[:match.start()] + clean[match.end():]
    note = " ".join(w for w in rest.split() if w not in REMINDER_WORDS).strip()
    message = (T("⏰ সময় হয়েছে! ", "⏰ Time's up! ") + note).strip()

    add_reminder(seconds, note, message)
    unit_en = {"ঘণ্টা": "hour(s)", "সেকেন্ড": "second(s)"}.get(unit_bn, "minute(s)")
    return T(f"ঠিক আছে, {bn(amount)} {unit_bn} পর মনে করিয়ে দেবো।", f"OK, I'll remind you in {amount} {unit_en}.")


def do_take_note(text):
    note = leftover(text)
    if not note:
        return T("কী লিখে রাখবো বলুন।", "What should I note down?")
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(NOTES_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {note}\n")
    return T(f"নোট রাখলাম: {note}", f"Noted: {note}")


def do_open_folder(text):
    for name, words in FOLDERS.items():
        if any(w in text for w in words):
            path = user_folder(name)
            os.startfile(path)
            return T(f"{name} ফোল্ডার খুলে দিলাম।", f"Opened the {name} folder.")
    return T("কোন ফোল্ডার খুলবো বুঝিনি", "Which folder?") + " (Downloads, Documents, Desktop, Pictures, Music, Videos)"


ENGLISH_WORDS = set("""i you he she it we they me my your the a an is are am was were be do does did
    what how why who where when which can could will would should please thanks thank hello hi hey good
    morning evening night fine ok okay yes no not and or but to of in on for with about tell me this that
    there here doing going name help know want need like love""".split())


def looks_english(text):
    """No Bangla letters and mostly English words → English (not for Banglish)."""
    if re.search(r"[\u0980-\u09FF]", text):
        return False
    words = re.findall(r"[a-zA-Z']+", text.lower())
    hits = sum(w in ENGLISH_WORDS for w in words)
    return bool(words) and hits >= max(1, len(words) * 0.5)


def do_greeting(text):
    if looks_english(text):
        return f"Hello! {name()} here, doing well. What can I do for you?"
    return f"হ্যালো! আমি {name()}, ভালো আছি। কী করতে পারি বলুন?"


def do_about_self(text):
    if looks_english(text):
        return (f"I'm {name()}, your own personal assistant! I can open apps, websites and folders, search, play music, "
                "control volume, take screenshots, lock/shutdown, tell time and date, set reminders and take notes. "
                f"When online, I chat through Gemini. I was built by {CREATOR_FULL_NAME}.")
    return (f"আমি {name()}, আপনার নিজের বানানো অ্যাসিস্ট্যান্ট! অ্যাপ/ওয়েবসাইট/ফোল্ডার খুলতে, সার্চ করতে, গান খুঁজতে, "
            "ভলিউম, স্ক্রিনশট, লক/শাটডাউন, সময়-তারিখ, রিমাইন্ডার আর নোট রাখতে পারি। "
            "পরপর কাজ দিতে 'tarpor' ব্যবহার করুন। "
            f"আমাকে বানিয়েছেন {CREATOR_FULL_NAME}।")


def do_creator(text):
    if looks_english(text):
        return f"I was built by {CREATOR_FULL_NAME}. He designed and taught me, and I keep learning from him every day."
    return f"আমাকে বানিয়েছেন {CREATOR_FULL_NAME}। উনিই আমাকে তৈরি করেছেন আর শিখিয়েছেন, আর আমি প্রতিদিন ওনার কাছ থেকে শিখছি।"


def do_thanks(text):
    if looks_english(text):
        return "You're welcome! 😊"
    return "আপনাকেও ধন্যবাদ! 😊"


ACTIONS = {
    "open_app": do_open_app, "open_website": do_open_website, "google_search": do_google_search,
    "youtube_play": do_youtube_play, "volume_up": do_volume_up, "volume_down": do_volume_down,
    "mute": do_mute, "screenshot": do_screenshot, "shutdown": do_shutdown, "restart": do_restart,
    "lock": do_lock, "tell_time": do_tell_time, "tell_date": do_tell_date,
    "set_reminder": do_set_reminder, "take_note": do_take_note, "open_folder": do_open_folder,
    "greeting": do_greeting, "about_self": do_about_self, "thanks": do_thanks, "creator": do_creator,
    "close_app": do_close_app,
    "play_pause": do_play_pause, "next_track": do_next_track, "previous_track": do_previous_track, "brightness_up": do_brightness_up, "brightness_down": do_brightness_down, "wifi_on": do_wifi_on, "wifi_off": do_wifi_off, "bluetooth_on": do_bluetooth_on, "bluetooth_off": do_bluetooth_off, "find_file": do_find_file, "type_text": do_type_text, "window_minimize": do_window_minimize, "window_maximize": do_window_maximize, "window_left": do_window_left, "window_right": do_window_right, "show_desktop": do_show_desktop, "read_clipboard": do_read_clipboard, "translate_clipboard": do_translate_clipboard, "send_enter": do_send_enter, "run_cell": do_run_cell, "run_all_cells": do_run_all_cells, "open_chat": do_open_chat, "message_person": do_message_person,
}
NEEDS_CONFIRM = {"shutdown": ("সত্যিই কম্পিউটার বন্ধ করবো?", "Really shut down the computer?"),
                 "restart": ("সত্যিই রিস্টার্ট করবো?", "Really restart the computer?")}


# ------------------------------------------------------------------
# The brain: split the sentence → understand → act → learn
# ------------------------------------------------------------------
# ------------------------------------------------------------------
# User-made skills (custom skills): new kinds of tasks without code
# ------------------------------------------------------------------
SKILL_TYPES = {
    "open_path": "প্রোগ্রাম/ফাইল/ফোল্ডার খোলা",
    "open_url": "ওয়েবসাইট খোলা",
    "hotkey": "কীবোর্ড শর্টকাট চাপা",
    "commands": "কয়েকটা কমান্ড পরপর চালানো",
    "reply": "নিজের মতো উত্তর দেওয়া (কথাবার্তা)",
}
SKILL_TYPES_EN = {
    "open_path": "Open a program/file/folder", "open_url": "Open a website", "hotkey": "Press a keyboard shortcut",
    "commands": "Run several commands in order", "reply": "Reply my own way (conversation)",
}

VK = {"ctrl": 0x11, "control": 0x11, "shift": 0x10, "alt": 0x12, "win": 0x5B, "windows": 0x5B,
      "tab": 0x09, "enter": 0x0D, "esc": 0x1B, "escape": 0x1B, "space": 0x20, "backspace": 0x08,
      "delete": 0x2E, "del": 0x2E, "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
      "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, "printscreen": 0x2C,
      "playpause": 0xB3, "nexttrack": 0xB0, "prevtrack": 0xB1}
VK.update({f"f{n}": 0x6F + n for n in range(1, 13)})


def parse_hotkey(value):
    codes = []
    for key in value.lower().replace(" ", "").split("+"):
        if key in VK:
            codes.append(VK[key])
        elif len(key) == 1 and key.isalnum():
            codes.append(ord(key.upper()))
        else:
            raise ValueError(T(f"'{key}' কী চিনি না।", f"I don't know the key '{key}'.") + " e.g. ctrl+shift+esc, win+d, alt+tab")
    if not codes:
        raise ValueError(T("কোনো কী দেননি।", "No keys given."))
    return codes


def press_hotkey(value):
    codes = parse_hotkey(value)
    for c in codes:
        ctypes.windll.user32.keybd_event(c, 0, 0, 0)
    for c in reversed(codes):
        ctypes.windll.user32.keybd_event(c, 0, 2, 0)


def custom_skills():
    return read_json(SKILLS_FILE, {})


def all_skills():
    """Own skills + others' skills from the shared folder (own first)."""
    skills = dict(shared_data()["skills"]) if setting("use_shared") else {}
    skills.update(custom_skills())
    return skills


def all_intent_names():
    names = dict(T(INTENT_NAMES, INTENT_NAMES_EN))
    names.update({key: skill["name"] + (" 👥" if skill.get("owner") else "") for key, skill in all_skills().items()})
    return names


def create_skill(name, kind, value):
    """Create a new skill or update the old one with the same name. Returns its id."""
    name, value = name.strip(), value.strip()
    if not name or not value:
        raise ValueError(T("কাজের নাম আর মান দুটোই লাগবে।", "A task needs both a name and a value."))
    if kind not in SKILL_TYPES:
        raise ValueError(T("অজানা ধরন।", "Unknown type."))
    if kind == "hotkey":
        parse_hotkey(value)
    if kind == "open_url" and not value.startswith(("http://", "https://")):
        value = "https://" + value
    value = value.strip('"')
    with FILE_LOCK:
        skills = custom_skills()
        key = next((k for k, v in skills.items() if v["name"] == name), None)
        if key is None:
            number = 1
            while f"custom_{number}" in skills:
                number += 1
            key = f"custom_{number}"
        skills[key] = {"name": name, "type": kind, "value": value}
        write_json(SKILLS_FILE, skills)
    return key


def run_custom(skill, depth):
    kind, value = skill["type"], skill["value"]
    if kind == "open_path":
        if os.path.exists(value):
            os.startfile(value)
        else:
            start(value)
    elif kind == "open_url":
        open_link(value, getattr(LOCAL, "full_text", ""))
    elif kind == "hotkey":
        press_hotkey(value)
    elif kind == "reply":
        return random.choice([r.strip() for r in value.split("|") if r.strip()])
    elif kind == "commands":
        if depth >= 3:
            return T("কমান্ডের ভেতরে কমান্ড খুব বেশি গভীরে চলে যাচ্ছে, থামালাম।", "Too many commands inside commands, so I stopped.")
        outer_text = getattr(LOCAL, "full_text", "")
        inner = run_chain(value, depth=depth + 1)
        LOCAL.full_text = outer_text
        LOCAL.failed = any(st.get("failed") or st.get("unknown") for st in inner["steps"])
        return f"{skill['name']}: " + " | ".join(st["reply"] for st in inner["steps"])
    return T(f"{skill['name']}: করে দিলাম।", f"{skill['name']}: done.")


def list_skills():
    skills = custom_skills()
    if not skills:
        return T("এখনো নিজের কোনো দক্ষতা বানাননি। উত্তরের নিচে 'ভুল' চেপে '➕ নতুন ধরনের কাজ' বেছে নিন।",
                 "No skills yet. Press 'Wrong' under a reply and choose '➕ A new kind of task'.")
    names = T(SKILL_TYPES, SKILL_TYPES_EN)
    return T("আপনার বানানো দক্ষতা:\n", "Your skills:\n") + "\n".join(
        f"• {v['name']} ({names[v['type']]}): {v['value']}" for v in skills.values()) + \
        T("\n\nবদলাতে একই নামে আবার বানান। মুছতে: সেটিংস → দক্ষতা ও রুটিন।",
          "\n\nTo change one, create it again with the same name. To delete: Settings → Skills & routines.")


# ------------------------------------------------------------------
# Gemini: the big brain and teacher for the local model
# ------------------------------------------------------------------
CHAT_MEMORY = []   # The last few questions and answers, so "tell me more" makes sense
GEMINI_PREFIX = r"^\s*(?:gemini|jemini|জেমিনি|জেমিনাই)\s*[:,]?\s*"


def saved_gemini_key():
    try:
        with open(GEMINI_KEY_FILE, encoding="utf-8") as f:
            key = f.read().strip()
        return key or None
    except OSError:
        return None


def gemini_key():
    """None when Gemini is off in settings, even with a key."""
    return saved_gemini_key() if setting("gemini_enabled") else None


GOOD_MODEL = {}              # For each kind, try the model that worked last time first
DEAD_MODELS = set()          # Models that returned 404 (retired)
RETRY_CODES = {404, 429, 500, 503, 504}
MODELS_FILE = os.path.join(HERE, "gemini_models.json")
SKIP_WORDS = ("tts", "image", "audio", "live", "embedding", "omni", "robotics", "computer-use")
FALLBACK_MODELS = {
    "image": ["gemini-3.1-flash-image", "gemini-2.5-flash-image", "gemini-3.1-flash-image-preview"],
    "tts": ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts", "gemini-3.1-flash-tts-preview",
            "gemini-2.5-flash-preview-tts"],
}
KIND_NAMES = {"text": "লেখার", "image": "ছবি বানানোর", "tts": "কণ্ঠের"}
IMAGES_DIR_NAME = "AI Images"
SPEECH_VOICE = "Kore"        # Gemini voice name (others: Puck, Charon, Aoede, Fenrir ...)


def rank_model(name):
    """lite first, then newer versions first; preview last."""
    version = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
    number = float(version.group(1)) if version else 99.0   # Treat "-latest" names as the newest
    return ("preview" in name or "exp" in name, "lite" not in name, -number, name)


def rank_image_model(name):
    """For images the full model first (not lite), newer versions first; preview last."""
    version = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
    number = float(version.group(1)) if version else 99.0
    return ("preview" in name, "lite" in name, -number, name)


def discover_models():
    """Fetch the Flash models enabled for this key and sort them by kind."""
    key = gemini_key()
    if not key:
        return None
    request = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=500",
        headers={"x-goog-api-key": key})
    with urllib.request.urlopen(request, timeout=20) as response:
        data = json.loads(response.read().decode("utf-8"))
    text, image, tts = [], [], []
    for m in data.get("models", []):
        name = m.get("name", "").removeprefix("models/")
        if "generateContent" not in m.get("supportedGenerationMethods", []) or "flash" not in name:
            continue
        if "tts" in name:
            tts.append(name)
        elif "image" in name:
            image.append(name)
        elif not any(word in name for word in SKIP_WORDS):
            text.append(name)
    text.sort(key=rank_model)
    image.sort(key=rank_image_model)
    tts.sort(key=rank_image_model)
    if text:
        write_json(MODELS_FILE, {"updated": datetime.datetime.now().isoformat(timespec="minutes"),
                                 "models": text, "image_models": image, "tts_models": tts})
    return text


def model_order(kind="text"):
    saved = read_json(MODELS_FILE, {})
    if kind == "text":
        names = saved.get("models") or GEMINI_MODELS
    else:
        names = saved.get(f"{kind}_models") or FALLBACK_MODELS[kind]
    order = [GOOD_MODEL.get(kind)] + names
    return [m for m in dict.fromkeys(order) if m and m not in DEAD_MODELS]


def refresh_models_in_background():
    def work():
        try:
            names = discover_models()
            if names:
                saved = read_json(MODELS_FILE, {})
                print(f"Gemini মডেল আপডেট: লেখার {len(names)}টা, ছবির {len(saved.get('image_models', []))}টা, "
                      f"কণ্ঠের {len(saved.get('tts_models', []))}টা")
        except Exception as error:
            print(f"Gemini মডেলের তালিকা আনা যায়নি, আগের তালিকা ব্যবহার করছি। ({type(error).__name__})")
        check_gemini()
    threading.Thread(target=work, daemon=True).start()


def check_gemini():
    """Ask a tiny question to check that Gemini really answers."""
    try:
        call_gemini("Reply with just: OK")
        print(f"Gemini সংযুক্ত ✅ (মডেল: {GEMINI_STATUS['model']})")
    except Exception as error:
        print(f"Gemini সংযোগ হয়নি ⚠️ {error}")


def call_one_model(model_name, body, key, timeout):
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


GEMINI_STATUS = {"state": "unknown", "detail": ("এখনো পরীক্ষা হয়নি", "Not checked yet"), "model": ""}


def set_status(state, detail="", model=""):
    previous = GEMINI_STATUS.get("state")
    if previous in ("online", "offline") and state != previous:
        if state == "online":
            notify("system", ("Gemini আবার সংযুক্ত", "Gemini is back online"), model)
        else:
            notify("system", ("Gemini-র সাথে সংযোগ নেই", "Gemini is offline"),
                   ("আপাতত নিজের মডেল আর স্মৃতি দিয়ে চলছি।", "Running on my own model and memory for now."))
    GEMINI_STATUS.update(state=state, detail=detail, model=model,
                         time=datetime.datetime.now().strftime("%H:%M"))


def gemini_request(body, kind="text", timeout=None):
    """Try the models for a kind one by one and return the full answer of the first that responds."""
    try:
        data, model_name = _gemini_request(body, kind, timeout)
    except RuntimeError as error:
        if kind == "text":
            set_status("offline", str(error).split("\n")[0])
        raise
    if kind == "text":
        set_status("online", ("সংযুক্ত", "Connected"), model_name)
    return data


def _gemini_request(body, kind="text", timeout=None):
    key = gemini_key()
    if not key:
        raise RuntimeError(T("Gemini চালু নেই। সেটিংস → Zoe ও Gemini থেকে চালু করে API key দিন।",
                             "Gemini is off. Turn it on and add your API key in Settings → Zoe & Gemini."))
    timeout = timeout or (GEMINI_TIMEOUT if kind == "text" else 60)
    deadline = time.monotonic() + GEMINI_TOTAL.get(kind, 150)
    problems = []
    for model_name in model_order(kind):
        left = deadline - time.monotonic()
        if left < 4:                              # Too much time has passed: stop instead of keeping the user waiting
            problems.append((model_name, "TimeoutError"))
            break
        try:
            data = call_one_model(model_name, body, key, min(timeout, left))
            GOOD_MODEL[kind] = model_name
            return data, model_name
        except urllib.error.HTTPError as error:
            try:
                detail = json.loads(error.read().decode("utf-8")).get("error", {}).get("message", "")
            except Exception:
                detail = ""
            if error.code in (401, 403):
                raise RuntimeError(T("Gemini key কাজ করছে না, বা এই key-তে এই সুবিধার অনুমতি নেই।",
                                     "The Gemini key isn't working, or it lacks access to this feature.")
                                   + (T("\nGoogle বলছে: ", "\nGoogle says: ") + detail[:200] if detail else ""))
            if error.code == 404:
                DEAD_MODELS.add(model_name)      # Retired, don't try again
            if error.code in RETRY_CODES:
                problems.append((model_name, str(error.code)))
                continue                         # This model is busy/missing, try the next
            problems.append((model_name, f"{error.code}: {detail[:120]}"))
            continue
        except urllib.error.URLError as error:
            raise RuntimeError(T("Gemini-র সাথে যোগাযোগ হচ্ছে না। ইন্টারনেট দেখুন।",
                                 "Can't reach Gemini. Check your internet.") + f" ({error.reason})")
        except (TimeoutError, OSError) as error:
            problems.append((model_name, type(error).__name__))
            continue
        except ValueError:
            problems.append((model_name, T("অপাঠ্য উত্তর", "unreadable reply")))
            continue

    codes = [p[1] for p in problems]
    listed = ", ".join(f"{m}: {c}" for m, c in problems) or T("কোনো মডেল পাওয়া যায়নি", "no models found")
    if codes and all(c == "429" for c in codes) and kind != "text":
        reason = T(f"আপনার ফ্রি key-তে Gemini-র {KIND_NAMES[kind]} মডেলের সীমা নেই বা শেষ হয়ে গেছে। "
                   "এটা Google-এর ফ্রি প্ল্যানের সীমাবদ্ধতা।",
                   f"Your free key has no (or no remaining) quota for Gemini {kind} models. "
                   "This is a limit of Google's free plan.")
    elif codes and all(c in ("503", "500", "504", "TimeoutError") for c in codes):
        reason = T(f"সব Gemini {KIND_NAMES[kind]} মডেল এখন ব্যস্ত। কিছুক্ষণ পর আবার চেষ্টা করুন।",
                   f"All Gemini {kind} models are busy right now. Try again shortly.")
    else:
        reason = T(f"কোনো Gemini {KIND_NAMES[kind]} মডেল থেকে উত্তর পাওয়া যায়নি।",
                   f"No answer from any Gemini {kind} model.")
    raise RuntimeError(reason + "\n(" + listed + ")")


def response_parts(data):
    try:
        return data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        reason = (data.get("promptFeedback") or {}).get("blockReason") if isinstance(data, dict) else None
        finish = None
        try:
            finish = data["candidates"][0].get("finishReason")
        except Exception:
            pass
        extra = reason or finish
        raise RuntimeError(T("Gemini কোনো উত্তর দেয়নি।", "Gemini gave no answer.") + (f" ({extra})" if extra else ""))


def parts_text(parts):
    return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


def call_gemini(prompt, want_json=False):
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if want_json:
        body["generationConfig"] = {"responseMimeType": "application/json"}
    text = parts_text(response_parts(gemini_request(body, "text")))
    if not text:
        raise RuntimeError(T("Gemini ফাঁকা উত্তর দিয়েছে। আবার চেষ্টা করুন।", "Gemini returned an empty answer. Try again."))
    return text


# ---- Understanding images ----
def gemini_look(question, data_url):
    match = re.match(r"data:(image/[\w.+-]+);base64,(.+)", data_url or "", re.S)
    if not match:
        raise RuntimeError(T("ছবিটা পড়া যায়নি। JPG বা PNG ছবি দিন।", "Couldn't read the image. Use a JPG or PNG."))
    question = question.strip() or T("এই ছবিতে কী আছে? বাংলায় বুঝিয়ে বলো।", "What is in this image?")
    body = {"contents": [{"role": "user", "parts": [
        {"inlineData": {"mimeType": match.group(1), "data": match.group(2)}},
        {"text": persona() + " " + LANGUAGE_RULE + "\n\nQuestion: " + question},
    ]}]}
    answer = parts_text(response_parts(gemini_request(body, "text", timeout=60)))
    if not answer:
        raise RuntimeError(T("Gemini ছবিটা নিয়ে কিছু বলেনি। আবার চেষ্টা করুন।", "Gemini said nothing about the image. Try again."))
    CHAT_MEMORY.append((f"[ছবি] {question}", answer))
    del CHAT_MEMORY[:-10]
    return answer


# ---- Making images ----
IMAGE_PREFIX = (r"^\s*(?:(?:chobi|chhobi|ছবি)\s*(?:banao|banaw|banau|bana|ako|eke dao|বানাও|আঁকো|এঁকে দাও)"
                r"|(?:chobi|chhobi|ছবি|image|draw|generate image)\s*:)\s*[:,]?\s*")


def gemini_make_image(prompt):
    prompt = prompt.strip()
    if not prompt:
        raise RuntimeError(T("কীসের ছবি বানাবো বলুন। যেমন:  chobi banao: সূর্যাস্তে নদীর পাড়ে নৌকা",
                             "What should I draw? e.g.  image: a boat on a river at sunset"))
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]}}
    parts = response_parts(gemini_request(body, "image"))
    image = next((p.get("inlineData") or p.get("inline_data") for p in parts
                  if (p.get("inlineData") or p.get("inline_data"))), None)
    note = parts_text(parts)
    if not image:
        raise RuntimeError(T("Gemini ছবি বানায়নি।", "Gemini didn't make an image.") + (f" ({note[:150]})" if note else ""))
    mime = image.get("mimeType") or image.get("mime_type") or "image/png"
    data = image["data"]
    extension = ".jpg" if "jpeg" in mime else ".png"
    folder = os.path.join(user_folder("Pictures"), IMAGES_DIR_NAME)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, datetime.datetime.now().strftime("ai_%Y%m%d_%H%M%S") + extension)
    import base64
    with open(path, "wb") as f:
        f.write(base64.b64decode(data))
    return T(f"ছবি বানিয়ে সেভ করেছি: {path}", f"Made the image and saved it: {path}") + (f"\n{note}" if note else ""), f"data:{mime};base64,{data}"


# ---- Speaking (TTS) ----
def clean_for_speech(text):
    text = re.sub(r"[*_#`>|•]", " ", text)
    text = re.sub(r"[\U0001F300-\U0001FAFF☀-➿️]", "", text)
    return re.sub(r"\s+", " ", text).strip()[:1500]


def pcm_to_wav(pcm, rate=24000, channels=1, width=2):
    import struct
    header = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, channels, rate, rate * channels * width, channels * width, width * 8)
    return header + b"data" + struct.pack("<I", len(pcm)) + pcm


def gemini_speak(text):
    import base64
    text = clean_for_speech(text)
    if not text:
        raise RuntimeError(T("বলার মতো কিছু নেই।", "Nothing to say."))
    body = {"contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": setting("speech_voice")}}}}}
    parts = response_parts(gemini_request(body, "tts"))
    audio = next((p.get("inlineData") or p.get("inline_data") for p in parts
                  if (p.get("inlineData") or p.get("inline_data"))), None)
    if not audio:
        raise RuntimeError(T("Gemini কণ্ঠ বানায়নি।", "Gemini didn't make the audio."))
    mime = audio.get("mimeType") or audio.get("mime_type") or ""
    raw = base64.b64decode(audio["data"])
    if "wav" in mime or "mpeg" in mime or "mp3" in mime or "ogg" in mime:
        return f"data:{mime};base64,{audio['data']}"
    rate = re.search(r"rate=(\d+)", mime)
    wav = pcm_to_wav(raw, int(rate.group(1)) if rate else 24000)
    return "data:audio/wav;base64," + base64.b64encode(wav).decode()


LANGUAGE_RULE = ("Always reply in the same language the user wrote in: English → English; "
                 "Bangla script → Bangla; Banglish (Bangla written in English letters) → Bangla in Bengali script. "
                 "If the user asks you to switch language, do so. Be friendly, natural and brief "
                 "(a few lines unless more detail is asked).")


# ------------------------------------------------------------------
# Personal facts about the user: local only, never sent to the hub
# ------------------------------------------------------------------
FACTS_FILE = os.path.join(HERE, "about_me.json")
PERSONAL_RE = re.compile(r"(?<![\w\u0980-\u09FF])(?:amar|amr|ami|amake|amay|amader|my|mine|me|i|i'm|im|i've|i'd|myself|"
                         r"আমার|আমি|আমাকে|আমায়|আমাদের)(?![\w\u0980-\u09FF])", re.I)
REMEMBER_FIRST = re.compile(r"^\s*(?:please\s+|plz\s+)?(?:remember(?:\s+that)?|mone\s+r[ae]kh\w*(?:\s+je)?|মনে\s+রে?খো?\w*(?:\s+যে)?)"
                            r"[\s,:]+(?P<fact>.+)$", re.I)
REMEMBER_LAST = re.compile(r"^(?P<fact>.+?)[\s,।.]+(?:mone\s+r[ae]kh\w*|মনে\s+রে?খো?\w*|remember\s+(?:that|it|this))\s*[.!।]?\s*$", re.I)
FORGET_RE = re.compile(r"^\s*(?:please\s+)?(?:forget(?:\s+that)?|bhule\s+jao(?:\s+je)?|ভুলে\s+যাও(?:\s+যে)?)[\s,:]+(?P<fact>.+)$", re.I)
ABOUT_ME_RE = re.compile(r"what do you know about me|amar\s+(?:somporke|shomporke|bepare)\s+(?:ki|kী)\s+jan|"
                         r"আমার\s+(?:সম্পর্কে|ব্যাপারে)\s+কী\s+জান", re.I)


def load_facts():
    return read_json(FACTS_FILE, [])


def add_fact(text):
    import uuid
    text = re.sub(r"\s+", " ", text).strip(" ,.।")[:300]
    if not text:
        return None
    with FILE_LOCK:
        facts = [f for f in load_facts() if f["text"].lower() != text.lower()]
        facts.append({"id": uuid.uuid4().hex[:10], "text": text, "time": datetime.datetime.now().isoformat(timespec="minutes")})
        write_json(FACTS_FILE, facts[-200:])
    return text


def delete_fact(fact_id):
    with FILE_LOCK:
        facts = load_facts()
        left = [f for f in facts if f["id"] != fact_id]
        write_json(FACTS_FILE, left)
    return len(left) != len(facts)


def fact_words(text):
    return [w for w in content_words(text) if not PERSONAL_RE.fullmatch(w)]


def best_fact(question, need=1):
    """The facts that best match the question (by real words)."""
    asked = fact_words(question)
    best, score = None, 0
    for fact in load_facts():
        known = fact_words(fact["text"])
        hits = sum(1 for w in asked if any(words_match(w, k) for k in known))
        if hits > score:
            best, score = fact, hits
    return best if score >= need else None


def facts_prompt():
    facts = load_facts()[-40:]
    if not facts:
        return ""
    return ("\nThings the user asked you to remember about them (private; use them naturally when relevant, "
            "never mention this list unless asked):\n" + "\n".join(f"- {f['text']}" for f in facts))


def personal_command(text):
    """Reply for "mone rekho ...", "bhule jao ...", "amar somporke ki jano", otherwise None."""
    plain = text.strip()
    if ABOUT_ME_RE.search(plain):
        facts = load_facts()
        if not facts:
            return T("এখনো আপনার সম্পর্কে কিছু মনে রাখিনি। বলুন, যেমন: mone rekho amar birthday 5 June",
                     "I haven't remembered anything about you yet. Try: remember that my birthday is 5 June")
        return T("আপনি আমাকে যা মনে রাখতে বলেছেন:\n", "What you've asked me to remember:\n") + "\n".join(f"• {f['text']}" for f in facts)
    forget = FORGET_RE.match(plain)
    if forget:
        fact = best_fact(forget.group("fact"))
        if not fact:
            return T("এমন কিছু মনে রাখা নেই।", "I don't have anything like that remembered.")
        delete_fact(fact["id"])
        return T(f"ভুলে গেলাম: {fact['text']}", f"Forgotten: {fact['text']}")
    match = REMEMBER_FIRST.match(plain) or REMEMBER_LAST.match(plain)
    if match and PERSONAL_RE.search(match.group("fact")):        # Only when it's about the user; otherwise a normal note
        saved = add_fact(match.group("fact"))
        if saved:
            return T(f"মনে রাখলাম: {saved} 🔒 (শুধু আপনার কাছে থাকবে, কারো সাথে শেয়ার হবে না)",
                     f"I'll remember: {saved} 🔒 (kept just for you, never shared)")
    if match:                                                    # Not about the user: save as a normal note
        return do_take_note(match.group("fact"))
    return None


def personal_answer(question):
    """Offline personal questions: "amar birthday kobe?" → answer from stored facts."""
    if not PERSONAL_RE.search(question) or not load_facts():
        return None
    fact = best_fact(question)
    if not fact:
        return None
    return T(f"আপনি বলেছিলেন: {fact['text']}", f"You told me: {fact['text']}")


def persona():
    return (f"Your name is {name()}. You are the user's personal computer assistant and friend, "
            f"running on their own Windows PC. If asked your name, say you are {name()}. "
            f"You were built by {CREATOR_FULL_NAME}; if asked who made, built, created or developed you, "
            f"say it was {CREATOR_FULL_NAME} (use this full name). You are not made by Google." + facts_prompt())


def history_text():
    """This chat's last few questions and answers (other chats don't leak in)."""
    chat_id = getattr(LOCAL, "chat_id", None)
    pairs = []
    if chat_id:
        chat = load_chat(chat_id) or {}
        last_user = None
        for m in chat.get("messages", []):
            if m.get("role") == "user":
                last_user = m.get("text", "")
            elif m.get("role") == "bot" and last_user is not None and m.get("text"):
                pairs.append((last_user, m["text"][:600]))
                last_user = None
    else:
        pairs = CHAT_MEMORY
    return "\n".join(f"User: {q}\nAssistant: {a}" for q, a in pairs[-6:])


def remember_chat(question, answer):
    CHAT_MEMORY.append((question, answer))
    del CHAT_MEMORY[:-12]


def gemini_chat(question):
    """Talk to Gemini directly (with gemini: ...)."""
    history = history_text()
    prompt = (persona() + " " + LANGUAGE_RULE + "\n\n"
              + (f"Conversation so far:\n{history}\n\n" if history else "")
              + f"User: {question}\nAssistant:")
    answer = call_gemini(prompt)
    remember_chat(question, answer)
    save_conversation(question, answer)
    return answer


UNSAFE_PLAN_RE = re.compile(r"\b(?:shutdown|shut\s+down|restart|reboot|format|delete|del|alt\+f4|rm|password|passcode|otp|pin|"
                            r"pay|payment|paypal|purchase|buy|checkout|bkash|nagad|card|sign\s*in|log\s*in)\b", re.I)
WAIT_RE = re.compile(r"^\s*(?:wait|opekkha\s+koro|অপেক্ষা\s+করো)\s+(\d{1,2})\s*(?:s|sec|seconds?|second|সেকেন্ড)?\s*$", re.I)
PRESS_RE = re.compile(r"^\s*press\s+([a-z0-9+ ]{1,40})\s*$", re.I)
URL_STEP_RE = re.compile(r"^\s*open\s+(?:website|site|url|link)\s+(https?://\S+)\s*$", re.I)


# ------------------------------------------------------------------
# Gemini's eyes: look at the screen and click/type to work in any app
# ------------------------------------------------------------------
CAPTURE_PS = r"""
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
Add-Type 'using System;using System.Runtime.InteropServices;public class ZoeDpi{[DllImport("user32.dll")]public static extern bool SetProcessDPIAware();}'
[ZoeDpi]::SetProcessDPIAware() | Out-Null
$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$x = __X__; $y = __Y__; $w = __W__; $h = __H__
if ($w -le 0) { $x = $b.X; $y = $b.Y; $w = $b.Width; $h = $b.Height }
$bmp = New-Object System.Drawing.Bitmap $w, $h
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($x, $y, 0, 0, $bmp.Size)
$scale = [Math]::Min(1.0, 1280.0 / $w)
$out = New-Object System.Drawing.Bitmap ([int]($w * $scale)), ([int]($h * $scale))
$g2 = [System.Drawing.Graphics]::FromImage($out)
$g2.InterpolationMode = 'HighQualityBicubic'
$g2.DrawImage($bmp, 0, 0, $out.Width, $out.Height)
$codec = [System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object { $_.MimeType -eq 'image/jpeg' }
$p = New-Object System.Drawing.Imaging.EncoderParameters 1
$p.Param[0] = New-Object System.Drawing.Imaging.EncoderParameter ([System.Drawing.Imaging.Encoder]::Quality), 75L
$ms = New-Object System.IO.MemoryStream
$out.Save($ms, $codec, $p)
"$x,$y,$w,$h;" + [Convert]::ToBase64String($ms.ToArray())
"""
VISION_STOP = threading.Event()   # Saying "stop" halts the screen task


def dpi_aware():
    if os.name == "nt" and not getattr(dpi_aware, "done", False):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
        dpi_aware.done = True


def window_rect(hwnd):
    import ctypes.wintypes as wt
    dpi_aware()
    rect = wt.RECT()
    ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def capture_screen(hwnd=None):
    """Picture of the screen (or one window) → (data url, (x, y, w, h))."""
    x = y = w = h = 0
    if hwnd:
        x, y, w, h = window_rect(hwnd)
        if w < 50 or h < 50:
            x = y = w = h = 0
    try:                                                   # With Pillow (antivirus blocks the PowerShell capture script)
        from PIL import ImageGrab
        import io
        dpi_aware()
        image = ImageGrab.grab(bbox=(x, y, x + w, y + h) if w else None, all_screens=False)
        if not w:
            w, h = image.size
        scale = min(1.0, 1280 / image.width)
        if scale < 1:
            image = image.resize((int(image.width * scale), int(image.height * scale)))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=75)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(), (x, y, w, h)
    except ImportError:
        pass
    script = CAPTURE_PS.replace("__X__", str(x)).replace("__Y__", str(y)).replace("__W__", str(w)).replace("__H__", str(h))
    raw = powershell(script, timeout=30)
    box, data = raw.strip().split(";", 1)
    return "data:image/jpeg;base64," + data.strip(), tuple(int(v) for v in box.split(","))


def gemini_json_look(prompt, data_url, timeout=45):
    match = re.match(r"data:(image/[\w.+-]+);base64,(.+)", data_url, re.S)
    body = {"contents": [{"role": "user", "parts": [
        {"inlineData": {"mimeType": match.group(1), "data": match.group(2)}}, {"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"}}
    raw = parts_text(response_parts(gemini_request(body, "text", timeout=timeout)))
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(raw)
    if isinstance(data, list):
        data = data[0] if data else {}
    return data if isinstance(data, dict) else {}


def mouse_click(x, y, double=False, right=False):
    dpi_aware()
    user32 = ctypes.windll.user32
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.12)
    down, up = (0x0008, 0x0010) if right else (0x0002, 0x0004)
    for _ in range(2 if double else 1):
        user32.mouse_event(down, 0, 0, 0, 0)
        user32.mouse_event(up, 0, 0, 0, 0)
        time.sleep(0.08)


def mouse_scroll(amount):
    ctypes.windll.user32.mouse_event(0x0800, 0, 0, int(amount) * 120, 0)


VISION_RULES = """Coordinates: x and y are the CENTER of the thing to click, as numbers from 0 to 1000 across the
screenshot's width (x) and height (y). Reply ONLY with JSON:
{"action": "click|double_click|right_click|type|key|scroll|wait|done|fail", "x": 0, "y": 0, "text": "",
 "keys": "", "amount": 0, "reason": "very short"}
- type: types text into the focused box (click the box first). key: keys like "enter", "ctrl+a", "esc", "tab".
- scroll: amount -5..5 (negative = down). wait: when something is still loading.
- done: the goal is fully reached and visible on screen. fail: impossible, or it needs a password, OTP, payment,
  purchase, deleting things, installing software, or changing security settings — never do those.
- Pop-ups: if a dialog, banner or pop-up blocks the goal, handle it first the sensible way — close sign-in, promo,
  "what's new", tips and cookie pop-ups (X, "Not now", "No thanks", "Skip", "Close", "Dismiss"); for "Save
  changes?" choose what fits the goal (never discard the user's work unless asked); accept harmless ones like
  "Enable editing" or "OK". Never sign in, buy, subscribe or grant extra permissions."""


def screen_agent(goal, hwnd=None, max_steps=12):
    """Gemini reaches a goal by looking at the screen step by step. Returns (success?, last words)."""
    if os.name != "nt":
        return False, T("স্ক্রিন দেখে কাজ শুধু Windows-এ হয়।", "Screen control only works on Windows.")
    if not gemini_key():
        return False, T("স্ক্রিন দেখে কাজ করতে Gemini key লাগে (সেটিংস → Zoe ও Gemini)।",
                        "Looking at the screen needs a Gemini key (Settings → Zoe & Gemini).")
    if UNSAFE_PLAN_RE.search(goal):
        return False, T("এই ধরনের কাজ (পাসওয়ার্ড, টাকা, মুছে ফেলা, বন্ধ করা) আমি স্ক্রিনে নিজে করি না।",
                        "I don't do this kind of thing (passwords, money, deleting, shutting down) on screen myself.")
    VISION_STOP.clear()
    if not hwnd:                                       # Bring forward the user's last working window, not Zoe's own
        target, _ = other_window()
        if target:
            bring_forward(target)
    done_steps = []
    for _ in range(max_steps):
        if VISION_STOP.is_set():
            return False, T("থামালাম।", "Stopped.")
        if hwnd:
            bring_forward(hwnd)
            time.sleep(0.3)
        data_url, (bx, by, bw, bh) = capture_screen(hwnd)
        history = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(done_steps[-8:])) or "(nothing yet)"
        prompt = (f'You are operating a Windows PC for the user. Goal: "{goal}"\n'
                  f"The image is the current screen{' (one window)' if hwnd else ''}.\nActions already done:\n{history}\n"
                  f"Choose the ONE next action.\n{VISION_RULES}")
        try:
            act = gemini_json_look(prompt, data_url)
        except Exception as error:
            return False, T("স্ক্রিন বুঝতে পারিনি: ", "Couldn't read the screen: ") + str(error)
        kind = str(act.get("action", "")).lower()
        reason = str(act.get("reason") or "")[:120]
        if kind == "done":
            return True, reason
        if kind == "fail" or not kind:
            return False, reason or T("পারলাম না।", "Couldn't do it.")
        try:
            px = bx + float(act.get("x", 500)) / 1000 * bw
            py = by + float(act.get("y", 500)) / 1000 * bh
        except (TypeError, ValueError):
            px, py = bx + bw / 2, by + bh / 2
        if kind in ("click", "double_click", "right_click"):
            mouse_click(px, py, double=kind == "double_click", right=kind == "right_click")
            done_steps.append(f"{kind} at ({act.get('x')},{act.get('y')}): {reason}")
        elif kind == "type":
            words = str(act.get("text") or "")
            if UNSAFE_PLAN_RE.search(reason) or re.search(r"password|পাসওয়ার্ড|otp", reason, re.I):
                return False, T("এখানে পাসওয়ার্ড/গোপন কিছু লাগবে, সেটা আপনি নিজে দিন।", "This needs a password or secret, please enter it yourself.")
            type_unicode(words)
            done_steps.append(f"typed '{words[:40]}'")
        elif kind == "key":
            keys = str(act.get("keys") or "enter").lower().replace(" ", "")
            if keys in ("alt+f4", "ctrl+w") or "delete" in keys:
                return False, T("বিপজ্জনক কী চাপতে চাইছিল, থামালাম।", "It wanted a risky key, so I stopped.")
            press_hotkey(keys)
            done_steps.append(f"pressed {keys}")
        elif kind == "scroll":
            mouse_scroll(max(-10, min(10, int(act.get("amount") or -3))))
            done_steps.append(f"scrolled {act.get('amount')}")
        else:
            time.sleep(1.5)
            done_steps.append("waited")
        time.sleep(1.0)
    return False, T("অনেকগুলো ধাপেও শেষ হলো না, থামালাম।", "It took too many steps, so I stopped.")


DO_RE = re.compile(r"^\s*(?:do|screen|chokh|চোখ|স্ক্রিনে)\s*:\s*(.+)$", re.I)


def do_screen_goal(text):
    goal = DO_RE.match(original_words(text)) or DO_RE.match(text)
    goal = goal.group(1).strip() if goal else text
    ok, said = screen_agent(goal)
    if ok:
        return T(f"করে দিলাম 👁 ({said})" if said else "করে দিলাম 👁", f"Done 👁 ({said})" if said else "Done 👁")
    return failed(T("স্ক্রিন দেখে করতে পারিনি: ", "Couldn't do it on screen: ") + said)


# ---- Open a chat by name (even without a number/username) ----
CHAT_NAME_RES = [
    re.compile(r"\b(?:to|for)\s+(?P<n>[^:]{1,40}?)\s*:", re.I),                                        # send … to rahim: hi
    re.compile(r"\b(?:chat|conversation|convo|inbox|messages?|chats)\s+(?:of|with|for|to)\s+(?P<n>.{1,40}?)(?:\s+(?:on|in)\s+\w+)?\s*$", re.I),
    re.compile(r"(?P<n>[^\s].{0,40}?)\s*(?:'s|’s|\s+er|-er|\s+এর|এর)\s+(?:\w+\s+)?(?:chat|conversation|inbox|চ্যাট|কনভারসেশন)", re.I),
    re.compile(r"(?P<n>[^\s].{0,40}?)\s+(?:ke|k|কে)\s+(?:\w+\s+)?(?:message|msg|text|mesej|মেসেজ|bolo|বলো|likho|লিখো|janao|জানাও)", re.I),
    re.compile(r"\b(?:message|msg|text)\s+(?P<n>[^:]{1,40}?)\s*(?::|$|\s+(?:saying|that)\b)", re.I),
    re.compile(r"^\s*tell\s+(?P<n>[^\s:]+)(?:\s*:|\s+(?:that|i|to|we|it|you|ami|kal|aj)\b)", re.I),   # tell tamim i am coming
]
NAME_JUNK = set("""open kholo khulo khol the a my amar on in te e er whatsapp wa wp whatsap insta instagram ig facebook fb
messenger telegram tg app chat send message msg to and ar then please plz ta ti একটা হোয়াটসঅ্যাপ খোলো খুলে দাও ওর এ তে""".split())


def chat_name_in(text):
    """A person's name from a sentence: "open whatsapp and open conversation of ece lord" → "ece lord"."""
    original = original_words(text)
    direct = re.match(r"^\s*(?:open_chat|message_person)\s+([^:]{1,40})", original, re.I)   # Gemini step "open_chat ece lord"
    if direct:
        return " ".join(w for w in direct.group(1).split() if w.lower() not in NAME_JUNK).strip()
    for pattern in CHAT_NAME_RES:
        for piece in re.split(r"\s+(?:and|ar|then|tarpor|আর|তারপর)\s+", original, flags=re.I)[::-1]:
            match = pattern.search(piece)
            if match:
                words = [w for w in match.group("n").strip(" ,.'\"").split() if w.lower() not in NAME_JUNK]
                name = " ".join(words).strip()
                if name and len(name) <= 40:
                    return name
    return ""


def verify_chat(hwnd, name):
    """Gemini looks at the screen to check the open chat really is this person's. None = couldn't check."""
    if not gemini_key():
        return None
    try:
        data_url, _ = capture_screen(hwnd)
        data = gemini_json_look(
            f'This is a chat app window. Which conversation is open in the main chat pane (the header above the messages)? '
            f'Is it the chat with "{name}" (ignore case, small spelling differences, emojis)? '
            'Reply ONLY JSON: {"open_chat": "<name in the header or empty>", "matches": true/false}', data_url, timeout=30)
        return bool(data.get("matches"))
    except Exception:
        log_error()
        return None


def chat_by_name(name, platform="whatsapp", message=None):
    """Open a chat by searching the app for the name; with a message, send only after verifying."""
    label = PLATFORMS[platform][1]
    app, score = best_app(platform)
    if os.name != "nt":
        return failed(T("এটা শুধু Windows-এ হয়।", "This only works on Windows."))
    if not app:
        return failed(T(f"এই পিসিতে {label} অ্যাপ পেলাম না। অ্যাপটা ইনস্টল করুন, অথবা নম্বর/ইউজারনেম শিখিয়ে দিন: "
                        f"\"mone rekho {name} er {platform} …\"",
                        f"I couldn't find the {label} app on this PC. Install it, or teach me the number/username: "
                        f"\"remember {name}'s {platform} …\""))
    launch_app(app)
    hwnd, _ = wait_for_window(PLATFORMS[platform][2], 25)
    if not hwnd or not bring_forward(hwnd):
        return failed(T(f"{label} খুললাম, কিন্তু উইন্ডোটা সময়মতো আসেনি।", f"I opened {label}, but its window didn't come up in time."))
    time.sleep(2.5)
    press_hotkey("esc")
    time.sleep(0.3)
    press_hotkey("ctrl+f")                      # The chat search box
    time.sleep(0.7)
    press_hotkey("ctrl+a")
    type_unicode(name)
    time.sleep(2.2)                             # Time for results to appear
    press_hotkey("down")
    time.sleep(0.3)
    press_hotkey("enter")
    time.sleep(1.8)
    ok = verify_chat(hwnd, name)
    if ok is False:                             # Wrong chat opened: find the right one by looking at the screen
        fixed, _ = screen_agent(f'In this {label} window, open the chat with "{name}" (use the search box, then click the right chat). '
                                f'Do not type or send any message.', hwnd, max_steps=8)
        ok = verify_chat(hwnd, name) if fixed else False
    if not message:
        if ok is False:
            return failed(T(f"{label}-এ '{name}' নামে চ্যাট খুঁজে পাইনি। নামটা যেভাবে সেভ করা আছে সেভাবে বলুন।",
                            f"I couldn't find a chat named '{name}' in {label}. Say the name as it's saved."))
        sure = "" if ok else T(" (মিলিয়ে দেখতে পারিনি, একবার দেখে নিন)", " (I couldn't double-check, please have a look)")
        return T(f"{label}-এ {name}-এর চ্যাট খুললাম{sure}।", f"Opened {name}'s {label} chat{sure}.")
    if ok is False:
        return failed(T(f"{label}-এ '{name}' এর চ্যাট নিশ্চিত হতে পারিনি, তাই কিছু পাঠাইনি।",
                        f"I couldn't be sure I had {name}'s chat in {label}, so I sent nothing."))
    time.sleep(0.4)
    type_unicode(message)
    time.sleep(0.3)
    if ok:
        tap_keys(0x0D)
        return T(f"{name}-কে {label}-এ পাঠালাম: {message}", f"Sent to {name} on {label}: {message}")
    return T(f"{name}-এর চ্যাটে লিখে রাখলাম, কিন্তু ঠিক চ্যাট কিনা মিলিয়ে দেখতে পারিনি (Gemini key/ইন্টারনেট লাগে)। "
             f"দেখে নিয়ে Enter চাপুন, বা বলুন \"send koro\"।",
             f"I typed it in {name}'s chat but couldn't double-check it's the right one (needs Gemini/internet). "
             f"Check and press Enter, or say \"send it\".")


ACTIONS["screen_task"] = do_screen_goal
# ------------------------------------------------------------------
# 📱 Phone: say it on the phone from anywhere and this PC's Zoe does it (through the online hub, encrypted)
# Only the phone and the PC have the key; the hub only sees locked text, which it deletes after 6 hours.
# ------------------------------------------------------------------
PHONE_KEY_FILE = os.path.join(HERE, "phone_key.txt")   # Never shared
PHONE_STATE = {"chat": None, "seen": {}, "last": 0.0, "connected": 0.0, "error": ""}
PHONE_WORDS_RE = re.compile(r"(?<![\w\u0980-\u09FF])(?:phone|fone|phn|mobile|mobail|ফোন|ফোনে|মোবাইল|মোবাইলে)(?:e|a|te|থেকে|ে)?"
                            r"(?![\w\u0980-\u09FF])", re.I)
CALL_RE = re.compile(r"(?<![\w\u0980-\u09FF])(?:call|kol|কল|ফোন\s*(?:দাও|করো|দে)|(?:phone|fone|phn)\s+(?:dao|daw|de|dey|koro|kor|kr))(?![a-z])", re.I)


def phone_key(create=False):
    try:
        with open(PHONE_KEY_FILE, encoding="utf-8") as f:
            key = f.read().strip()
        if len(key) >= 40:
            return key
    except OSError:
        pass
    if not create:
        return ""
    key = base64.urlsafe_b64encode(os.urandom(32)).decode().rstrip("=")
    with FILE_LOCK, open(PHONE_KEY_FILE, "w", encoding="utf-8") as f:
        f.write(key)
    return key


def phone_keys(key):
    import hashlib
    import hmac as hmac_mod
    raw = base64.urlsafe_b64decode(key + "=" * (-len(key) % 4))
    part = lambda label: hmac_mod.new(raw, label, hashlib.sha256).digest()
    return {"enc": part(b"zoe-enc"), "mac": part(b"zoe-mac"), "box": hashlib.sha256(part(b"zoe-box")).hexdigest()}


def phone_stream(enc_key, nonce, length):
    import hashlib
    import hmac as hmac_mod
    out = bytearray()
    counter = 0
    while len(out) < length:
        out += hmac_mod.new(enc_key, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        counter += 1
    return bytes(out[:length])


def phone_seal(keys, obj):
    import hashlib
    import hmac as hmac_mod
    plain = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    nonce = os.urandom(16)
    cipher = bytes(a ^ b for a, b in zip(plain, phone_stream(keys["enc"], nonce, len(plain))))
    tag = hmac_mod.new(keys["mac"], nonce + cipher, hashlib.sha256).digest()[:16]
    return base64.urlsafe_b64encode(nonce + cipher + tag).decode().rstrip("=")


def phone_open(keys, text):
    import hashlib
    import hmac as hmac_mod
    raw = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    nonce, cipher, tag = raw[:16], raw[16:-16], raw[-16:]
    if len(raw) < 33 or not hmac_mod.compare_digest(hmac_mod.new(keys["mac"], nonce + cipher, hashlib.sha256).digest()[:16], tag):
        raise ValueError("bad message")
    return json.loads(bytes(a ^ b for a, b in zip(cipher, phone_stream(keys["enc"], nonce, len(cipher)))).decode("utf-8"))


def phone_link(key=None):
    url = hub_url()
    key = key or phone_key()
    if not url or not key:
        return ""
    return url.split("#")[0].split("?")[0] + "?app=phone#k=" + key


def phone_send(obj):
    key = phone_key()
    if not key or not hub_url():
        return False
    keys = phone_keys(key)
    obj.setdefault("t", int(time.time() * 1000))
    try:
        hub_call("phone_reply", box=keys["box"], msg=phone_seal(keys, obj), timeout=30)
        return True
    except Exception:
        return False


PHONE_LOCK = threading.Lock()


def phone_chat_id():
    """Phone conversations are also kept on the PC in a chat called "📱 ফোন"."""
    with PHONE_LOCK:
        return _phone_chat_id()


def _phone_chat_id():
    saved = read_json(os.path.join(HERE, "phone_chat.json"), {}).get("id")
    if saved and load_chat(saved):
        return saved
    chat = create_chat()
    chat["title"] = "📱 ফোন"
    save_chat(chat)
    write_json(os.path.join(HERE, "phone_chat.json"), {"id": chat["id"]})
    return chat["id"]


def phone_number(entry):
    number = entry.get("phone") or entry.get("whatsapp") or ""
    digits = re.sub(r"\D", "", number)
    if not digits:
        return ""
    return "+" + digits if digits.startswith("880") or len(digits) > 11 else digits


def phone_action(text):
    """Things to do on the phone itself: calls, WhatsApp messages/chats, opening sites or apps. Returns (reply, [buttons]) or None."""
    plain = PHONE_WORDS_RE.sub(" ", PHONE_PLACE_RE.sub(" ", text))
    found = find_contact(plain)
    wants_call = bool(CALL_RE.search(plain))
    if wants_call or (found and re.search(r"message|msg|chat|মেসেজ|চ্যাট|likho|লিখো|bolo|বলো|janao|জানাও", plain, re.I)):
        if not found:
            name = chat_name_in(plain) or re.sub(r"(?i)\b(?:ke|k|কে|call|kol|কল|dao|daw|দাও|koro|করো|ekta|একটা)\b", " ", plain).strip()
            return (T(f"'{name}'-এর নম্বর জানি না। বলুন: \"mone rekho {name or 'X'} er phone 01XXXXXXXXX\"",
                      f"I don't know {name}'s number. Say: \"remember {name or 'X'}'s phone 01XXXXXXXXX\""), [])
        key, entry = found
        number = phone_number(entry)
        if wants_call:
            if not number:
                return (T(f"{entry['name']}-এর ফোন নম্বর জানা নেই। বলুন: \"mone rekho {entry['name']} er phone 01XXXXXXXXX\"",
                          f"I don't know {entry['name']}'s number. Say: \"remember {entry['name']}'s phone 01XXXXXXXXX\""), [])
            return (T(f"{entry['name']}-কে কল করতে নিচের বাটনে চাপুন।", f"Tap the button to call {entry['name']}."),
                    [{"label": T(f"📞 {entry['name']}-কে কল", f"📞 Call {entry['name']}"), "url": "tel:" + number}])
        if entry.get("whatsapp"):
            message = message_text(original_words(plain), entry) if re.search(r"message|msg|মেসেজ|likho|লিখো|bolo|বলো|janao|জানাও", plain, re.I) else ""
            url = f"https://wa.me/{entry['whatsapp']}" + (f"?text={urllib.parse.quote(message)}" if message else "")
            return (T(f"ফোনের WhatsApp-এ {entry['name']}-এর চ্যাট খুলতে বাটনে চাপুন" + (", লেখা তৈরি থাকবে, শুধু Send চাপবেন।" if message else "।"),
                      f"Tap to open {entry['name']}'s chat in WhatsApp on your phone" + (", the text will be ready, just press Send." if message else ".")),
                    [{"label": T("💬 WhatsApp-এ খুলুন", "💬 Open in WhatsApp"), "url": url}])
        for platform in ("instagram", "messenger", "telegram"):
            if entry.get(platform):
                url = {"instagram": f"https://ig.me/m/{entry[platform]}", "messenger": f"https://m.me/{entry[platform]}",
                       "telegram": f"https://t.me/{entry[platform]}"}[platform]
                return (T(f"{entry['name']}-এর {PLATFORMS[platform][1]} চ্যাট খুলতে বাটনে চাপুন।", f"Tap to open {entry['name']}'s {PLATFORMS[platform][1]} chat."),
                        [{"label": f"💬 {PLATFORMS[platform][1]}", "url": url}])
    intent, confidence = understand(plain.strip().lower())
    if intent == "youtube_play":
        query = leftover(without_browser(plain.lower())).strip() or "music"
        return (T(f"ফোনে YouTube-এ '{query}' খুলতে চাপুন।", f"Tap to open '{query}' on YouTube."),
                [{"label": "▶ YouTube", "url": "https://www.youtube.com/results?search_query=" + urllib.parse.quote(query)}])
    if intent == "google_search":
        query = leftover(plain.lower()).strip()
        return (T(f"ফোনে '{query}' খুঁজতে চাপুন।", f"Tap to search '{query}'."),
                [{"label": "🔎 Google", "url": "https://www.google.com/search?q=" + urllib.parse.quote(query)}])
    name, url = find_in(EMAIL_RE.sub(" ", plain), SITES)
    if url:
        return (T(f"ফোনে {name} খুলতে চাপুন (অ্যাপ থাকলে অ্যাপেই খুলবে)।", f"Tap to open {name} on your phone (in its app if installed)."),
                [{"label": f"↗ {name}", "url": url}])
    return None


def phone_handle(item, keys):
    try:
        message = phone_open(keys, item)
    except Exception:
        return                                              # Someone else's or a damaged message: silently skip
    mid = str(message.get("id", ""))[:40]
    if not mid or mid in PHONE_STATE["seen"]:
        return
    PHONE_STATE["seen"][mid] = time.time()
    PHONE_STATE["last"] = time.time()
    age = time.time() - float(message.get("t", 0)) / 1000
    kind = message.get("type")
    LOCAL.lang = LAST_LANG[0] if LAST_LANG else "bn"
    if kind == "hello":
        try:
            suggest = [s["text"] if isinstance(s, dict) else str(s) for s in suggestions()][:6]
        except Exception:
            suggest = []
        phone_send({"type": "hello", "re": mid, "suggest": suggest, "version": APP_VERSION})
        return
    if kind != "cmd":
        return
    text = str(message.get("text", ""))[:2000].strip()
    if not text:
        return
    if age > 15 * 60:                                       # The PC was off: suddenly doing an old task isn't right
        phone_send({"type": "reply", "re": mid, "result": {"steps": [{"reply": T(
            f"পিসি বন্ধ ছিল, তাই \"{text}\" এতক্ষণ পরে আর করিনি। এখন করতে চাইলে আবার বলুন।",
            f"The PC was off, so I didn't do \"{text}\" this late. Say it again if you still want it.")}]}})
        return
    LOCAL.chat_id = phone_chat_id()
    LOCAL.full_text = text
    opens = []
    action = phone_action(text) if (PHONE_WORDS_RE.search(text) or CALL_RE.search(text)) else None
    if action:
        reply, opens = action
        result = {"steps": [{"text": text, "intent": "phone", "reply": reply}]}
    else:
        result = run_chain(text, bool(message.get("confirmed")))
    try:
        record(LOCAL.chat_id, None if message.get("confirmed") else text, result)
    except Exception:
        log_error()
    slim = {"steps": [{"reply": str(s.get("reply", ""))[:4000], "intent": s.get("intent")} for s in result.get("steps", [])]}
    if result.get("confirm"):
        confirm = result["confirm"]
        slim["confirm"] = {"question": str(confirm.get("question") or confirm.get("text") or confirm) if isinstance(confirm, dict) else str(confirm)}
    phone_send({"type": "reply", "re": mid, "result": slim, "open": opens})


def phone_loop():
    """Check the hub for phone messages; often while the phone is active, otherwise now and then."""
    while True:
        key = phone_key()
        if not key or not hub_url():
            time.sleep(20)
            continue
        keys = phone_keys(key)
        try:
            items = hub_call("phone_take", box=keys["box"], timeout=30).get("items") or []
            PHONE_STATE.update(connected=time.time(), error="")
        except Exception as error:
            PHONE_STATE["error"] = str(error)
            time.sleep(30)
            continue
        for item in items:
            threading.Thread(target=phone_handle, args=(item, keys), daemon=True).start()
        cutoff = time.time() - 3600
        PHONE_STATE["seen"] = {k: v for k, v in PHONE_STATE["seen"].items() if v > cutoff}
        time.sleep(2.5 if time.time() - PHONE_STATE["last"] < 600 else 6)


# ---- "YouTube always in Edge", "everything in Chrome" — remember a browser per site ----
ALWAYS_RE = re.compile(r"sob\s*somoy|shob\s*somoy|sobsomoy|always|every\s*time|ekhon\s*theke|erpor\s*theke|from\s+now|default|"
                       r"protibar|prottek\s*bar|সবসময়|সব\s*সময়|এখন\s*থেকে|এরপর\s*থেকে|প্রতিবার|shikhe\s*rakh|mone\s*rakh|শিখে\s*রাখ",
                       re.I)
EVERYTHING_RE = re.compile(r"sob\s*kichu|sobkichu|shob\s*kichu|everything|all\s+(?:sites|links)|baki\s*(?:sob|gula)|"
                           r"বাকি\s*সব|সবকিছু|সব\s*কিছু", re.I)


def mentions(text, table):
    """Which names appear where in the sentence: [(position, name, value)]"""
    text = EMAIL_RE.sub(" ", text)
    found = {}
    for name, (words, value) in table.items():
        for w in words:
            pattern = rf"(?<![\w\u0980-\u09FF]){re.escape(w)}(?![\w\u0980-\u09FF])" if len(w) <= 3 else re.escape(w)
            for m in re.finditer(pattern, text):
                if name not in found or m.start() < found[name][0]:
                    found[name] = (m.start(), name, value)
    return sorted(found.values())


def browser_mentions(text):
    lower = text.lower()
    hits = []
    for code, (words, _, _) in BROWSERS.items():
        for w in words:
            for m in re.finditer(rf"(?<![\w\u0980-\u09FF]){re.escape(w)}(?![a-z])", lower):
                hits.append((m.start(), code))
    return sorted(hits)


def is_site_browser_rule(text):
    return bool(ALWAYS_RE.search(text) or EVERYTHING_RE.search(text)) and bool(browser_mentions(text))


def do_site_browser(text):
    sites = mentions(text, SITES)
    browsers = browser_mentions(text)
    if not browsers:
        return failed(T("কোন ব্রাউজারে খুলবো বলুন, যেমন: \"youtube sobsomoy edge e khulba\"",
                        "Which browser? e.g. \"always open youtube in edge\""))
    done = []
    used = set()
    for pos, name, url in sites:                          # The nearest (following) browser for each site
        after = [b for b in browsers if b[0] > pos]
        code = (after[0] if after else min(browsers, key=lambda b: abs(b[0] - pos)))[1]
        used.add(code if after else None)
        remember_site_browser(url, code, named_profile(code, text) if os.name == "nt" and browser_exe(code) else None)
        done.append(f"{name} → {BROWSER_NAMES[code]}")
    everything = EVERYTHING_RE.search(text)
    if everything or not sites:
        here = everything.start() if everything else 0
        after = [b for b in browsers if b[0] > here]
        code = (after[0] if after else browsers[0])[1]
        update_settings({"browser": code})
        done.insert(0, T(f"বাকি সব → {BROWSER_NAMES[code]}", f"everything else → {BROWSER_NAMES[code]}"))
    return T("ঠিক আছে, শিখে রাখলাম: " + "; ".join(done) + "। আর আপনি কোনো সাইট যে ব্রাউজারে খুলতে বলবেন, পরের বার থেকে সেটা নিজেই সেখানে খুলবো।",
             "Got it: " + "; ".join(done) + ". And whichever browser you open a site in, I'll use it for that site next time.")


ACTIONS["site_browser"] = do_site_browser
# ---- Calls from WhatsApp on the PC: "lord ke call dao", "das ke video call dao" ----
CALL_NAME_RES = [
    re.compile(r"(?P<n>[^\s].{0,40}?)\s+(?:ke|k|কে|re|রে)\s+(?:\S+\s+){0,3}?(?:video\s+|ভিডিও\s+)?(?:call|kol|কল|ফোন|phone|fone|phn)", re.I),
    re.compile(r"\b(?:video\s+)?call\s+(?:to\s+)?(?P<n>.{1,40}?)(?:\s+(?:on|in|via|from)\s+\w+)?\s*$", re.I),
]


def call_name_in(text):
    original = original_words(text)
    for pattern in CALL_NAME_RES:
        match = pattern.search(original)
        if match:
            words = [w for w in match.group("n").split() if w.lower() not in NAME_JUNK and
                     w.lower() not in ("video", "ভিডিও", "voice", "audio", "ekta", "একটা")]
            if words:
                return " ".join(words)
    return ""


def do_call_person(text):
    video = bool(re.search(r"video|ভিডিও", text, re.I))
    kind = T("ভিডিও কল", "video call") if video else T("কল", "call")
    found = find_contact(text)
    name = found[1]["name"] if found else (call_name_in(text) or chat_name_in(text))
    if not name:
        return failed(T("কাকে কল করবো? যেমন: \"lord ke whatsapp e call dao\"", "Who should I call? e.g. \"call lord on whatsapp\""))
    if os.name != "nt":
        return failed(T("এটা শুধু Windows-এ হয়।", "This only works on Windows."))
    if found and found[1].get("whatsapp") and best_app("whatsapp")[0]:
        start(f"whatsapp://send?phone={found[1]['whatsapp']}")          # Number known: open that chat directly
        hwnd, _ = wait_for_window("whatsapp", 25)
        if not hwnd:
            return failed(T("WhatsApp খুললো না।", "WhatsApp didn't open."))
        bring_forward(hwnd)
        time.sleep(3)
    else:
        opened = chat_by_name(name, "whatsapp")
        if LOCAL.failed:
            return opened
        hwnd, _ = wait_for_window("whatsapp", 5)
    if not gemini_key():
        return T(f"{name}-এর WhatsApp চ্যাট খুললাম। কল বাটনটা (উপরে ডানদিকে 📞) এখন আপনি চাপুন — নিজে চাপতে আমার Gemini key লাগে।",
                 f"Opened {name}'s WhatsApp chat. Press the call button (📞, top right) — pressing it myself needs a Gemini key.")
    icon = "video camera icon" if video else "phone (telephone handset) icon"
    ok, said = screen_agent(
        f'The WhatsApp chat with "{name}" is open. Start a {"VIDEO" if video else "VOICE"} call: click the {icon} in the '
        f'chat header at the top right. If a small menu opens, click "{"Video call" if video else "Voice call"}". '
        f'Reply done as soon as the call screen (Calling…/Ringing) appears. Never type anything. If the chat header shows a '
        f'different name than "{name}", fail.', hwnd, max_steps=5)
    if ok:
        return T(f"WhatsApp-এ {name}-কে {kind} দিচ্ছি 📞", f"Calling {name} on WhatsApp 📞")
    return failed(T(f"{name}-এর চ্যাট খুলেছি, কিন্তু {kind}-এর বাটন চাপতে পারিনি ({said})। উপরে ডানদিকের 📞 চাপুন।",
                    f"I opened {name}'s chat but couldn't press the {kind} button ({said}). Press 📞 at the top right."))


ACTIONS["call_person"] = do_call_person
# ------------------------------------------------------------------
# Opening files, Windows Settings pages, the camera, and tasks inside apps
# ------------------------------------------------------------------
APP_FILE_TYPES = {   # Which file types open in which app
    "word": (".docx", ".doc", ".rtf", ".odt"), "excel": (".xlsx", ".xls", ".csv", ".ods"),
    "powerpoint": (".pptx", ".ppt"), "notepad": (".txt", ".md", ".log", ".csv", ".json", ".py", ".ini"),
    "pdf": (".pdf",), "photos": (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"),
    "vlc": (".mp4", ".mkv", ".avi", ".mp3", ".wav"), "vs code": (".py", ".js", ".html", ".css", ".json", ".md", ".txt"),
}
APP_EXES = {"word": "winword", "excel": "excel", "powerpoint": "powerpnt", "notepad": "notepad", "vs code": "code"}
OPEN_FILE_JUNK = FILE_WORDS | set("""on in with using diye dia te e word excel powerpoint ppt notepad vscode vs code app the file named
open kholo khulo khol খোলো খুলো and ar then pdf photo document doc""".split())


def app_named_in(text):
    lower = text.lower()
    for name in APP_FILE_TYPES:
        if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", lower) or (name == "powerpoint" and re.search(r"\bppt\b", lower)) \
                or (name == "vs code" and "vscode" in lower):
            return name
    last = context_app()
    for name in APP_FILE_TYPES:
        if name in last.lower():
            return name
    return ""


def find_files_fuzzy(words, limit=10, seconds=6.0):
    """Close-spelling file search for typos."""
    import difflib
    home = os.path.expanduser("~")
    roots = [p for p in (user_folder(f) for f in ("Desktop", "Documents", "Downloads", "Pictures", "Videos", "Music")) if os.path.isdir(p)]
    if os.path.isdir(os.path.join(home, "OneDrive")):
        roots.append(os.path.join(home, "OneDrive"))
    stop_at = time.monotonic() + seconds
    scored = []
    for root in roots:
        for folder, dirs, files in os.walk(root):
            if time.monotonic() > stop_at:
                break
            depth = folder[len(root):].count(os.sep)
            dirs[:] = [] if depth >= 5 else [d for d in dirs if not d.startswith(".") and d.lower() not in SKIP_DIRS]
            for filename in files:
                parts = re.findall(r"[a-z0-9\u0980-\u09FF]+", os.path.splitext(filename.lower())[0])
                if not parts:
                    continue
                score = sum(max(difflib.SequenceMatcher(None, w, p).ratio() for p in parts) for w in words) / len(words)
                if score >= 0.8:
                    scored.append((score, os.path.join(folder, filename)))
    scored.sort(key=lambda item: -item[0])
    return [path for _, path in scored[:limit]]


def do_open_file(text):
    """"open vocabulary on word" → find Vocabulary.docx and open it in Word."""
    app = app_named_in(text)
    words = [w for w in WORD_RE.findall(text.lower()) if w not in OPEN_FILE_JUNK and len(w) > 1]
    if not words:
        return failed(T("কোন ফাইল খুলবো? নামের একটা অংশ বলুন, যেমন \"open vocabulary file\"।",
                        "Which file? Say part of its name, e.g. \"open vocabulary file\"."))
    paths = find_files(words, limit=10)
    if not paths and len(words) > 1:
        paths = find_files(words[:1], limit=10)
    if not paths:
        paths = find_files_fuzzy(words)                       # typo: "voacbulary" → Vocabulary.docx
    if not paths:
        return failed(T(f"'{' '.join(words)}' নামের কোনো ফাইল পেলাম না (ডেস্কটপ, ডকুমেন্টস, ডাউনলোডস, ছবি, ভিডিও, গান আর OneDrive-এ খুঁজেছি)।",
                        f"No file named '{' '.join(words)}' in Desktop, Documents, Downloads, Pictures, Videos, Music or OneDrive."))
    wanted = APP_FILE_TYPES.get(app, ())
    fitting = [p for p in paths if p.lower().endswith(wanted)] if wanted else []
    path = (fitting or paths)[0]
    name = os.path.basename(path)
    note = ""
    if app and wanted and not fitting:
        note = T(f" ({app}-এ এই ধরনের ফাইল খোলে না, তাই নিজের অ্যাপে খুললাম)", f" ({app} can't open this kind of file, so I used its own app)")
        app = ""
    try:
        if app in APP_EXES and app != "word":
            subprocess.Popen(["cmd", "/c", "start", "", APP_EXES[app], path], creationflags=NO_WINDOW)
        else:
            os.startfile(path)                                # .docx → Word, .pdf → PDF app, etc.
    except Exception as error:
        return failed(T(f"'{name}' খুলতে পারলাম না: {error}", f"Couldn't open '{name}': {error}"))
    remember_app(app or os.path.splitext(name)[1])
    more = T(f"\n(আরও {bn(len(paths) - 1)}টা মিলেছে)", f"\n({len(paths) - 1} more matched)") if len(paths) > 1 else ""
    return T(f"খুললাম: {name}{note}{more}", f"Opened: {name}{note}{more}")


def do_new_document(text):
    """"open word and take a blank document" → a new blank document in Word."""
    lower = text.lower()
    if re.search(r"excel|sheet|workbook|শিট", lower):
        app, exe, args = "Excel", "excel", []
    elif re.search(r"powerpoint|ppt|slide|presentation|স্লাইড", lower):
        app, exe, args = "PowerPoint", "powerpnt", []
    elif re.search(r"notepad|নোটপ্যাড", lower):
        app, exe, args = "Notepad", "notepad", []
    else:
        app, exe, args = "Word", "winword", ["/w"]          # /w = a blank document straight away, without the start screen
    subprocess.Popen(["cmd", "/c", "start", "", exe] + args, creationflags=NO_WINDOW)
    remember_app(app)
    if app in ("Excel", "PowerPoint"):
        hwnd, _ = wait_for_window(app, 25)
        if hwnd and gemini_key():
            time.sleep(3)
            ok, _ = screen_agent(f"In {app}'s start screen, click the blank {'workbook' if app == 'Excel' else 'presentation'} "
                                 "to create a new empty file. Close any pop-up first.", hwnd, max_steps=5)
            if ok:
                return T(f"{app}-এ নতুন ফাঁকা ফাইল খুললাম।", f"Opened a new blank file in {app}.")
        return T(f"{app} খুললাম — শুরুর পাতায় \"Blank\" চাপুন।", f"Opened {app} — press \"Blank\" on its start page.")
    return T(f"{app}-এ নতুন ফাঁকা ডকুমেন্ট খুললাম।", f"Opened a new blank document in {app}.")


SETTINGS_PAGES = [   # (words that mean it, ms-settings address, name)
    (r"apps?\b|installed|uninstall|অ্যাপ", "ms-settings:appsfeatures", "Apps"),
    (r"default\s*apps?|ডিফল্ট", "ms-settings:defaultapps", "Default apps"),
    (r"display|screen|resolution|scale|ডিসপ্লে|স্ক্রিন", "ms-settings:display", "Display"),
    (r"sound|audio|volume|speaker|mic|সাউন্ড", "ms-settings:sound", "Sound"),
    (r"bluetooth|devices?|ব্লুটুথ", "ms-settings:bluetooth", "Bluetooth & devices"),
    (r"wi-?fi|network|internet|ওয়াইফাই|নেট", "ms-settings:network-wifi", "Wi-Fi"),
    (r"update|আপডেট", "ms-settings:windowsupdate", "Windows Update"),
    (r"battery|power|ব্যাটারি", "ms-settings:batterysaver", "Battery"),
    (r"storage|disk|space|স্টোরেজ", "ms-settings:storagesense", "Storage"),
    (r"wallpaper|background|personali[sz]|theme|ওয়ালপেপার|থিম", "ms-settings:personalization-background", "Personalization"),
    (r"dark|light\s*mode|colou?rs?|রং", "ms-settings:colors", "Colors"),
    (r"privacy|camera\s*permission|প্রাইভেসি", "ms-settings:privacy", "Privacy & security"),
    (r"account|password|sign-?in|অ্যাকাউন্ট", "ms-settings:accounts", "Accounts"),
    (r"time|date|clock|সময়|তারিখ", "ms-settings:dateandtime", "Time & date"),
    (r"language|keyboard|typing|ভাষা|কিবোর্ড", "ms-settings:regionlanguage", "Language"),
    (r"notification|নোটিফিকেশন", "ms-settings:notifications", "Notifications"),
    (r"mouse|touchpad|মাউস", "ms-settings:mousetouchpad", "Mouse"),
    (r"printer|প্রিন্টার", "ms-settings:printers", "Printers"),
    (r"startup|স্টার্টআপ", "ms-settings:startupapps", "Startup apps"),
    (r"about|pc\s*info|ram|processor|specs?|পিসির তথ্য", "ms-settings:about", "About"),
]


def settings_page_in(text):
    lower = text.lower()
    if not re.search(r"setting|সেটিং", lower) and not recent_app().lower().startswith("settings"):
        return None
    rest = re.sub(r"(?<![\w\u0980-\u09FF])(?:settings?|সেটিংস?|open|kholo|khulo|go\s+to|and|ar|then|e|te|jao|যাও|খোলো|the|page|section|option)(?![\w\u0980-\u09FF])", " ", lower)
    for pattern, uri, name in SETTINGS_PAGES:
        if re.search(pattern, rest):
            return uri, name
    return None


def do_settings_page(text):
    page = settings_page_in(text) or settings_page_in("settings " + text)
    if not page:
        start("ms-settings:")
        remember_app("Settings")
        return T("সেটিংস খুললাম।", "Opened Settings.")
    uri, name = page
    start(uri)
    remember_app("Settings")
    return T(f"সেটিংসের {name} পাতা খুললাম।", f"Opened Settings → {name}.")


def camera_window():
    for hwnd, title, exe, klass in visible_windows():
        if title.strip().lower() in ("camera", "ক্যামেরা") or exe.lower() == "windowscamera.exe":
            return hwnd
    return None


def do_camera(text):
    """Take a photo / start-stop video in the Windows Camera app."""
    lower = text.lower()
    video = bool(re.search(r"video|record|ভিডিও|রেকর্ড", lower))
    stop = bool(re.search(r"stop|bondho|thamao|sesh|বন্ধ|থামাও|শেষ", lower))
    hwnd = camera_window()
    if not hwnd:
        start("microsoft.windows.camera:")
        hwnd, _ = wait_for_window("Camera", 20)
        if not hwnd:
            return failed(T("ক্যামেরা অ্যাপ খুললো না।", "The Camera app didn't open."))
        time.sleep(3.5)                                     # The camera takes a moment to start
    bring_forward(hwnd)
    remember_app("Camera")
    time.sleep(0.6)
    if video and not stop and gemini_key():
        ok, said = screen_agent("In the Windows Camera app, switch to VIDEO mode if it is in photo mode (the video camera icon "
                                "on the right side), then click the record button once to START recording. Done when the "
                                "recording timer is visible.", hwnd, max_steps=5)
        if ok:
            return T("ভিডিও রেকর্ড শুরু করলাম 🎥 — থামাতে বলুন \"video bondho koro\"।",
                     "Started recording 🎥 — say \"stop video\" to stop.")
        return failed(T(f"ভিডিও শুরু করতে পারিনি ({said})। ক্যামেরা অ্যাপে ভিডিও মোডে গিয়ে রেকর্ড বাটন চাপুন।",
                        f"Couldn't start the video ({said}). Switch to video mode and press record."))
    press_hotkey("space")                                   # In the Camera app, Space = take a photo / start-stop video
    if video and stop:
        return T("ভিডিও থামালাম। Pictures → Camera Roll-এ আছে।", "Stopped the video. It's in Pictures → Camera Roll.")
    if video:
        return T("রেকর্ড বাটন চাপলাম 🎥 (ক্যামেরা ভিডিও মোডে থাকলে রেকর্ড হচ্ছে)।",
                 "Pressed record 🎥 (it records if the camera is in video mode).")
    return T("ছবি তুললাম 📸 Pictures → Camera Roll-এ আছে।", "Took a photo 📸 It's in Pictures → Camera Roll.")


def do_in_app(text):
    """Tasks inside the app opened just before: "open word and <this>" → done by looking at the screen."""
    app = recent_app()
    goal = re.sub(r"^\s*in\s+[\w ]{1,30}:\s*", "", original_words(text) or text)
    hwnd = None
    if app:
        hwnd, _ = wait_for_window(app.split()[0], 12)
        if hwnd:
            bring_forward(hwnd)
            time.sleep(1.5)
    ok, said = screen_agent(f'In the {app or "open"} app: {goal}', hwnd)
    if ok:
        return T(f"করে দিলাম 👁 ({said})" if said else "করে দিলাম 👁", f"Done 👁 ({said})" if said else "Done 👁")
    return failed(T(f"{app or 'অ্যাপ'}-এর ভেতরে এটা করতে পারিনি: {said}", f"Couldn't do that inside {app or 'the app'}: {said}"))


ACTIONS.update({"open_file": do_open_file, "new_document": do_new_document, "settings_page": do_settings_page,
                "camera": do_camera, "in_app": do_in_app})

OPEN_FILE_RE = re.compile(r"(?:open|kholo|khulo|খোলো)\b.*\b(?:file|document|doc|docx|pdf|ফাইল)\b|"
                          r"\b(?:file|ফাইল)\s+(?:ta\s+|টা\s+)?(?:open\s+koro|open\s+kro|kholo|khulo|khol|খোলো|খুলো|খুলে\s+দাও)\b|\b(?:open|kholo)\s+.+\s+(?:on|in|with|diye|e|te)\s+"
                          r"(?:word|excel|powerpoint|ppt|notepad|vs\s*code|vscode)\b|\.(?:docx?|xlsx?|pptx?|pdf|txt)\b", re.I)
NEW_DOC_RE = re.compile(r"\b(?:blank|new|notun|empty|faka)\s+(?:(?:word|excel|powerpoint|ppt|notepad)\s+)?(?:document|doc|file|page|workbook|sheet|presentation|slide)|"
                        r"নতুন\s+(?:ডকুমেন্ট|ফাইল)|ফাঁকা\s+(?:ডকুমেন্ট|পাতা)", re.I)
CAMERA_RE = re.compile(r"(?:take|tolo|tulo|tule|nao|তোলো|তুলে)\b.*\b(?:photo|picture|pic|selfie|chobi|chhobi|ছবি)|"
                       r"(?:photo|picture|pic|selfie|chobi|chhobi|ছবি)\s+(?:ta\s+|ekta\s+)?(?:tolo|tulo|tule\s+dao|nao|tule\s+nao|তোলো|তুলে\s+দাও|নাও)|"
                       r"(?:start|star|begin|record|shuru|chalu|stop|bondho|thamao|শুরু|বন্ধ)\s*(?:a\s+|ekta\s+)?(?:video|ভিডিও)|"
                       r"(?:video|ভিডিও)\s+(?:ta\s+)?(?:record|start|shuru|stop|bondho|thamao|koro|kro|tolo|nao|রেকর্ড|শুরু|বন্ধ|থামাও|করো|তোলো)", re.I)


# ---- Screen recording with Snipping Tool (Win+Shift+R) ----
SCREEN_REC_RE = re.compile(r"screen\s*(?:record|recorder|recording)|record\s+(?:the\s+|my\s+)?screen|স্ক্রিন\s*রেকর্ড|"
                           r"snipping\s*tool.*(?:record|video)|(?:record|video).*snipping\s*tool", re.I)
REC_STOP_RE = re.compile(r"stop|bondho|thamao|sesh|off|বন্ধ|থামাও|শেষ", re.I)


def mouse_drag(x1, y1, x2, y2):
    dpi_aware()
    user32 = ctypes.windll.user32
    user32.SetCursorPos(int(x1), int(y1))
    time.sleep(0.15)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    for step in range(1, 11):                               # move in steps so the overlay sees a real drag
        user32.SetCursorPos(int(x1 + (x2 - x1) * step / 10), int(y1 + (y2 - y1) * step / 10))
        time.sleep(0.03)
    user32.mouse_event(0x0004, 0, 0, 0, 0)


def snipping_window():
    for hwnd, title, exe, klass in visible_windows():
        if exe.lower() in ("snippingtool.exe", "screenclippinghost.exe") or "snipping" in title.lower():
            return hwnd
    return None


def do_screen_record(text):
    """Start/stop a Snipping Tool screen recording of the whole screen."""
    if os.name != "nt":
        return failed(T("এটা শুধু Windows-এ হয়।", "This only works on Windows."))
    if REC_STOP_RE.search(text):
        hwnd = snipping_window()
        if gemini_key():
            ok, said = screen_agent("A Snipping Tool screen recording is running. Click the STOP button (red square) on its small "
                                    "recording toolbar at the top of the screen. Done when the recording has stopped and the "
                                    "Snipping Tool window with the video appears.", None, max_steps=4)
            if ok:
                return T("রেকর্ডিং থামালাম ⏹ ভিডিও Videos → Screen Recordings-এ জমা হয় (না হলে Snipping Tool-এ Save চাপুন)।",
                         "Stopped recording ⏹ The video goes to Videos → Screen Recordings (or press Save in Snipping Tool).")
        return T("উপরের ছোট টুলবারে লাল ⏹ (Stop) চাপুন।", "Press the red ⏹ (Stop) on the small toolbar at the top.")
    dpi_aware()
    width, height = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    press_hotkey("win+shift+r")                             # Snipping Tool's record mode
    time.sleep(2.0)
    if re.search(r"part|area|region|ongsho|অংশ|select", text, re.I):
        return T("রেকর্ড মোড চালু করেছি — যে অংশ রেকর্ড করবেন মাউস দিয়ে টেনে বাছুন, তারপর Start চাপুন।",
                 "Record mode is on — drag over the area to record, then press Start.")
    mouse_drag(2, 2, width - 3, height - 3)                 # select the whole screen
    time.sleep(1.2)
    remember_app("Snipping Tool")
    if gemini_key():
        ok, said = screen_agent("Snipping Tool's screen recording overlay is open with the whole screen selected. Click the "
                                "'Start' button on its toolbar at the top to begin recording. Done as soon as a recording "
                                "timer or countdown is visible.", None, max_steps=4)
        if ok:
            return T("পুরো স্ক্রিন রেকর্ড শুরু করলাম 🔴 থামাতে বলুন \"screen record bondho koro\"।",
                     "Started recording the whole screen 🔴 Say \"stop screen recording\" to stop.")
    return T("রেকর্ড মোড চালু করে পুরো স্ক্রিন বেছে দিয়েছি — উপরের টুলবারে Start চাপুন।",
             "Record mode is on with the whole screen selected — press Start on the toolbar at the top.")


ACTIONS["screen_record"] = do_screen_record


def rule_intent(step):
    """New tasks that are clear from the sentence alone: (intent, 1.0) or None."""
    head = step.split(":", 1)[0]
    if SCREEN_REC_RE.search(head):
        return "screen_record"
    if CAMERA_RE.search(head):
        return "camera"
    if NEW_DOC_RE.search(head):
        return "new_document"
    if settings_page_in(head) and (re.search(r"setting|সেটিং", head, re.I) or recent_app().lower() == "settings"):
        return "settings_page"
    last = context_app().lower()
    plain_open = re.fullmatch(r"\s*(?:open|kholo|khulo|খোলো)\s+(?:the\s+|my\s+)?([\w\u0980-\u09FF .-]{2,40}?)(?:\s+(?:ta|টা|file|ফাইল))?\s*", head, re.I) or \
        re.fullmatch(r"\s*([\w\u0980-\u09FF .-]{2,40}?)\s+(?:file\s+|ফাইল\s+)?(?:ta\s+|টা\s+)?(?:open\s+koro|open\s+kro|kholo|khulo|khol|খোলো|খুলো|খুলে\s+দাও)\s*", head, re.I)
    if plain_open and any(a in last for a in ("word", "excel", "powerpoint", "notepad", "code")) and \
            not find_in(plain_open.group(1), SITES)[1] and not best_app(app_target(plain_open.group(1)))[0] and \
            not find_in(plain_open.group(1), APPS)[1] and \
            not re.search(r"folder|ফোল্ডার|downloads?|documents?|desktop|pictures|settings?|সেটিংস|chat|চ্যাট", plain_open.group(1), re.I):
        return "open_file"                                    # "open word and open vocabulary" → a file, inside Word
    if OPEN_FILE_RE.search(head) and not re.search(r"\b(?:find|search|khojo|khuje|খুঁজে|খোঁজো|kothay|where)\b", head, re.I):
        return "open_file"
    return None


PHONE_PLACE_RE = re.compile(r"(?<![\w\u0980-\u09FF])(?:(?:phone|fone|phn|mobile|mobail)\s*(?:e|a|te|theke|dia|diye|from|on)|"
                            r"(?:on|from|in)\s+(?:my\s+)?(?:phone|mobile)|ফোনে|ফোন\s*থেকে|মোবাইলে|মোবাইল\s*থেকে)(?![\w\u0980-\u09FF])", re.I)


def do_phone_task(text):
    """"phone e das ke call dao" said on the PC → send a message with a button to the phone."""
    action = phone_action(text)
    if not action:
        return failed(T("ফোনে এটা কীভাবে করবো বুঝিনি। ফোনে কল, WhatsApp, YouTube বা কোনো সাইট খোলাতে পারি।",
                        "I don't know how to do that on the phone. I can call, WhatsApp, YouTube or open a site there."))
    reply, opens = action
    if not opens:
        return reply
    if not phone_key() or not phone_send({"type": "notify", "title": "Zoe", "text": reply, "open": opens}):
        return failed(T("ফোন যুক্ত নেই। সেটিংস → 📱 ফোন থেকে যুক্ত করুন।", "No phone connected. Connect one in Settings → 📱 Phone."))
    return T("ফোনে পাঠালাম 📱 — ফোনের Zoe-তে বাটনটা চাপুন।", "Sent to your phone 📱 — tap the button in Zoe there.")


ACTIONS["phone_task"] = do_phone_task


def phone_action_hint(step):
    return bool(re.search(r"message|msg|chat|whatsapp|youtube|yt|মেসেজ|চ্যাট", step, re.I))


def is_call_command(step):
    head = step.split(":", 1)[0]
    return bool(CALL_RE.search(head)) and not re.search(r"message|msg|text|likho|লিখো|মেসেজ|call me|call korbo|callback|call dio", head, re.I)






def plan_step(step):
    """Do Gemini's small plan steps (wait, press keys, open a link) directly; the rest like normal commands."""
    match = WAIT_RE.match(step)
    if match:
        seconds = min(int(match.group(1)), 20)
        time.sleep(seconds)
        return T(f"{bn(seconds)} সেকেন্ড অপেক্ষা করলাম", f"waited {seconds}s")
    match = PRESS_RE.match(step)
    if match and not UNSAFE_PLAN_RE.search(step):
        press_hotkey(match.group(1).replace(" ", ""))
        return T(f"চাপলাম: {match.group(1)}", f"pressed {match.group(1)}")
    match = URL_STEP_RE.match(step)
    if match:
        open_link(match.group(1), step)
        return T(f"খুললাম: {match.group(1)}", f"opened {match.group(1)}")
    return None


def run_plan(step, plan, depth, confirmed):
    """Run the steps Gemini taught; learn them as a skill unless there's a typing step."""
    joined = " ; ".join(plan["steps"])
    outer_text = getattr(LOCAL, "full_text", "")
    inner = run_chain(joined, depth=depth + 1, confirmed=confirmed)
    LOCAL.full_text = outer_text
    if inner.get("confirm"):
        return inner
    done = " → ".join(st.get("reply", "").split("\n")[0][:60] for st in inner.get("steps", []))
    personal = any(re.match(r"\s*type\s*:", x, re.I) for x in plan["steps"])
    broken = any(st.get("failed") or st.get("unknown") or st.get("offline_unknown") for st in inner.get("steps", []))
    learned = ""
    if broken:
        learned = T("\n✗ সব ধাপ হয়নি, তাই এটা শিখে রাখিনি।", "\n✗ Not every step worked, so I didn't save this.")
    elif not personal and depth == 0:                  # Next time the same task runs without Gemini
        try:
            key = create_skill(plan["name"], "commands", joined)
            learn(step, key)
            train_in_background()
            notify("learned", ("Gemini নতুন কাজ শেখাল", "Gemini taught a new task"),
                   (f"'{step}' → {plan['name']}: {joined}", f"'{step}' → {plan['name']}: {joined}"))
            learned = T("\n✓ শিখে রাখলাম, পরের বার নিজেই পারবো (সেটিংস → দক্ষতা ও রুটিন থেকে বদলানো বা মোছা যায়)।",
                        "\n✓ Learned it; next time I'll do it by myself (edit or delete in Settings → Skills & routines).")
        except Exception:
            log_error()
    elif personal:
        learned = T("\n(এতে আপনার লেখা আছে, তাই এটা একবারের জন্য করলাম, শিখে রাখিনি।)",
                    "\n(This had your own text in it, so I did it once and didn't save it.)")
    steps_text = "\n".join(f"  {bn(i + 1)}. {x}" for i, x in enumerate(plan["steps"]))
    head = plan["answer"] or T(f"{plan['name']}: এভাবে করলাম", f"{plan['name']}: here's how I did it")
    return {"text": step, "intent": None, "gemini": True, "failed": broken, "label": T("Gemini শেখাল", "Taught by Gemini"),
            "reply": f"{head}\n{steps_text}\n{done}{learned}"}


# When Gemini picks an action, it rewrites the sentence as a plain English command in this style, so names/text are caught correctly
CANON = {
    "open_app": "open whatsapp", "close_app": "close whatsapp", "open_website": "open youtube.com",
    "google_search": "search google for rain in dhaka", "youtube_play": "play arijit singh songs on youtube",
    "open_chat": "open whatsapp chat of rahim", "message_person": "send whatsapp message to rahim: are you coming?",
    "type_text": "type: hello how are you", "send_enter": "send it", "set_reminder": "remind me in 10 minutes to drink water",
    "take_note": "note: buy milk", "site_browser": "always open youtube in edge", "call_person": "call das on whatsapp", "open_file": "open vocabulary file on word", "new_document": "new blank document in word", "settings_page": "open settings apps page", "camera": "take a photo with camera", "screen_record": "start screen recording", "in_app": "in word: make the title bold", "find_file": "find file resume", "open_folder": "open downloads folder",
}


def parse_json_reply(raw):
    """Read Gemini's JSON however it arrives (double-wrapped, extra text around it, broken). Never show raw JSON."""
    text = str(raw or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    for _ in range(3):
        try:
            data = json.loads(text)
        except ValueError:
            start_at = text.find("{")
            try:
                data = json.JSONDecoder().raw_decode(text[start_at:])[0] if start_at >= 0 else None
            except ValueError:
                data = None
        if isinstance(data, str):                  # JSON written inside JSON
            text = data.strip()
            if text.startswith("{"):
                continue
            return {"intent": "chat", "answer": text}
        if data is not None:
            return data
        break
    found = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    if found:
        try:
            return {"intent": "chat", "answer": json.loads(f'"{found.group(1)}"')}
        except ValueError:
            pass
    if text.startswith("{") or '"intent"' in text:
        return {"intent": "chat", "answer": T("দুঃখিত, উত্তরটা ঠিকমতো পড়তে পারিনি, আবার বলুন।", "Sorry, I couldn't read that answer, please say it again.")}
    return {"intent": "chat", "answer": text}


COMMAND_VOCAB = set("""open close chat of with to send message whatsapp telegram messenger instagram play on youtube search google
for type remind me in at minutes minute hours hour seconds note find file folder the a an and it its is my app website com
songs song video videos music downloads documents desktop pictures always edge chrome firefox volume up down""".split())


def added_words(step, clean):
    """Gemini's rewrite adds names/words not in this message (pulled from earlier context) → don't learn or cache it."""
    said = set(re.findall(r"[a-z0-9\u0980-\u09FF]+", step.lower()))
    extra = [w for w in re.findall(r"[a-z0-9\u0980-\u09FF]+", clean.lower())
             if w not in said and w not in COMMAND_VOCAB and not w.isdigit() and len(w) > 1]
    return bool(extra) or len(step.split()) <= 1


# The answer said "opening it" but chose no action — a false promise, so ask again
PROMISE_RE = re.compile(r"(?:করে\s*দিচ্ছি|খুলে\s*দিচ্ছি|ওপেন\s*করে|ক্লোজ\s*করে|বন্ধ\s*করে\s*দিচ্ছি|পাঠিয়ে\s*দিচ্ছি|চালু\s*করে|"
                        r"kore\s*dicchi|khule\s*dicchi|i'?m\s+(?:opening|closing|sending)|i\s+will\s+(?:open|close|send)|"
                        r"let me\s+(?:open|close|send)|opening\s+(?:it|the|whatsapp))", re.I)


def gemini_converse(step, nudge=""):
    """Gemini decides: an action command (which one) or conversation (with an answer)."""
    names = {k: v for k, v in all_intent_names().items() if k not in CHAT_INTENTS}
    choices = "\n".join(f'- "{key}": {name}' + (f' (command style: "{CANON[key]}")' if key in CANON else "")
                         for key, name in names.items())
    history = history_text()
    prompt = f"""{persona()} {LANGUAGE_RULE}

{f"Conversation so far:{chr(10)}{history}{chr(10)}" if history else ""}
The user now says: "{step}"
{('App opened a moment ago (in front now): ' + recent_app() + '. If the request is something to do INSIDE that app, choose "in_app" with command "in ' + recent_app() + ': <goal>".') if recent_app() else ''}
{nudge}
Computer actions you can trigger:
{choices}

Decide with these rules:
1. Pick an action ONLY if this message itself explicitly asks the computer to do it now
   (e.g. "open notepad", "search google for X", "play arijit songs", "volume down").
2. Corrections, clarifications, reactions and follow-ups about a QUESTION are chat —
   e.g. "no, I meant flooding", "I was asking about X, not Y", "what about tomorrow?". Answer them in context.
   BUT if the follow-up wants the PC to do something — redo the last task another way ("why chrome? whatsapp is
   in my desktop app", "na, app e kholo"), or agree to do it ("koro", "do it", "ha", "ok kore dao") — it is an
   ACTION: choose the action (or plan) and write the full command from the conversation, e.g. "open whatsapp chat of das".
   A chat answer cannot do anything on the PC, so NEVER say in a chat answer that you are opening, closing,
   sending or doing something. If the PC must do it, it is an action or a plan.
3. Questions about facts, advice or explanations are chat — answer them yourself.
   Use the search action only when the user explicitly says search / google / khojo / খোঁজো.
4. When unsure whether it is a question or a request to do something, choose chat.
5. Users write Bangla, English or Banglish (Bangla in English letters), often with typos and extra words.
   Understand the meaning, not the exact words: "wp te rahim er chat ta khulo" = open_chat, "ece lord ke bolo ami asbo" =
   message_person. "open app X" / "X kholo" for any program on the PC (WhatsApp, Word, VS Code, Telegram…) = open_app.
6. If the user asks the computer to DO something that no single action above can do, but it can be done
   with a short sequence of basic steps, make a plan. Each step must be one of these, written exactly so:
   "open app <name>", "open website <https://full-url>", "wait <seconds>", "press <keys>" (e.g. press ctrl+t,
   press win+e, press ctrl+shift+n), "type: <text>", "send" (presses Enter), "close <app or site>",
   "do: <goal on the screen>" (Zoe looks at the screen and clicks/types until the goal is done — use it for
   anything inside a desktop app that keys alone can't do), or a command for one action from the list above
   written in its command style (e.g. "open whatsapp chat of rahim", "volume up", "take a screenshot").
   To message someone or open their chat, use ONE step like "send whatsapp message to rahim: hi" — never
   split it into open app + search + type.
   Use at most 8 steps; put "wait 2" or "wait 3" after opening something that needs to load.
   Never plan shutting down, restarting, deleting files, payments, purchases, passwords or signing in.

Reply ONLY with JSON: {{"intent": "<one key from the list, chat, or plan>", "command": "", "answer": "<text>", "name": "", "steps": []}}
- Action → intent = that key, answer = "", command = the request rewritten in that action's command style
  (keep names, messages, numbers and times exactly as the user gave them; leave it "" if the action has no style).
  Put in the command ONLY what the user asked for now. Never add a song, video, person, text or search from earlier
  in the conversation unless the user clearly points back to it ("again", "abar", "oita", "same one", "koro").
  "yt khulo" / "open youtube" just opens YouTube → open_website with command "open youtube.com".
- Chat → intent = "chat", answer = your natural reply to the user.
- Plan → intent = "plan", name = a short name for the task, steps = the list of steps,
  answer = one short line saying what you will do."""
    data = parse_json_reply(call_gemini(prompt, want_json=True))
    if isinstance(data, list):
        data = data[0] if data and isinstance(data[0], dict) else {}
    if not isinstance(data, dict):
        data = {"intent": "chat", "answer": str(data)}
    intent = data.get("intent")
    if intent in names:
        command = str(data.get("command") or "").strip()
        LOCAL.rewritten = command if command and len(command) < 400 and not UNSAFE_PLAN_RE.search(command) else ""
        return intent, ""
    if intent == "plan" and isinstance(data.get("steps"), list) and data["steps"]:
        steps = [str(x).strip() for x in data["steps"] if str(x).strip()][:8]
        if steps and not any(UNSAFE_PLAN_RE.search(x) for x in steps):
            return "__plan__", {"name": str(data.get("name") or step)[:60].strip(), "steps": steps,
                                "answer": str(data.get("answer") or "").strip()}
    answer = (data.get("answer") or "").strip()
    if answer and not nudge and PROMISE_RE.search(answer):
        return gemini_converse(step, "IMPORTANT: your last reply promised to do something on the PC but chose chat, so "
                                     "nothing happened. If the user wants the PC to do it, choose the action or a plan now.")
    if answer:
        remember_chat(step, answer)
    return None, answer


# ---- Memory: store Gemini's answers for offline use ----
MEMORY_CACHE = {"stamp": None, "items": [], "vectorizer": None, "matrix": None}


def save_conversation(question, answer):
    with FILE_LOCK, open(CONVO_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="minutes"),
                            "q": question, "a": answer}, ensure_ascii=False) + "\n")


def load_memory():
    try:
        stat = os.stat(CONVO_FILE)
        own_stamp = (stat.st_size, stat.st_mtime)
    except OSError:
        own_stamp = None
    shared = shared_data() if setting("use_shared") else {"memory": [], "stamp": None}
    if own_stamp is None and not shared["memory"]:
        return []
    stamp = (own_stamp, shared["stamp"])
    if MEMORY_CACHE["stamp"] != stamp:
        items = {}
        for q, a in shared["memory"]:                       # Others' memory first, then the user's own (own wins)
            items[q.strip().lower()] = a
        if own_stamp:
            with FILE_LOCK, open(CONVO_FILE, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        items[row["q"].strip().lower()] = row["a"]   # Keep the latest answer for the same question
                    except (ValueError, KeyError):
                        continue
        items = list(items.items())[-5000:]
        MEMORY_CACHE.update(stamp=stamp, items=items, vectorizer=None, matrix=None)
        if items:
            vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
            MEMORY_CACHE["matrix"] = vectorizer.fit_transform([q for q, _ in items])
            MEMORY_CACHE["vectorizer"] = vectorizer
    return MEMORY_CACHE["items"]


QUESTION_WORDS = set("""what whats is are was were the a an of to in on for and or do does did can could would should will
how why who whom whose where when which tell me about please explain my your you i it its this that there be
ki kি keno kivabe kemne kothay kokhon ke kon kara ache achhe hoy hoi holo hobe amake bolo bolen bolun ektu jodi
কী কি কেন কিভাবে কীভাবে কোথায় কখন কে কোন কারা আছে হয় হলো হবে আমাকে বলো বলুন একটু যদি এর এটা ওটা তা""".split())


def content_words(text):
    words = WORD_RE.findall((text or "").lower())
    return [w for w in words if w not in QUESTION_WORDS and (len(w) > 1 or w.isdigit())]


def words_match(a, b):
    """Same word, or the same start (রংধনু/রংধনুর, capital/capitals)."""
    return a == b or (min(len(a), len(b)) >= 4 and a[:4] == b[:4] and (a.startswith(b[:-1]) or b.startswith(a[:-1])))


def memory_answer(question):
    """Return the answer to the closest question asked to Gemini before.
    Letter similarity alone isn't enough: the question's real words (japan, photosynthesis...) must match too,
    otherwise saying "I don't know" beats giving a wrong answer."""
    items = load_memory()
    if not items:
        return None, 0.0
    scores = (MEMORY_CACHE["matrix"] @ MEMORY_CACHE["vectorizer"].transform([question.lower()]).T).toarray().ravel()
    asked = content_words(question)
    for index in scores.argsort()[::-1][:8]:
        if scores[index] < MEMORY_MATCH:
            break
        known = content_words(items[index][0])
        if asked:
            covered = sum(1 for w in asked if any(words_match(w, k) for k in known)) / len(asked)
            extra = sum(1 for k in known if not any(words_match(k, w) for w in asked))
            if covered < 0.5 or extra > max(2, len(asked)):
                continue
        return items[index][1], float(scores[index])
    return None, float(scores.max())


HANG_LOG = os.path.join(LOCAL_HOME, "hang_log.txt")     # On this PC; where a stuck task got stuck


def report_stuck(path, thread_id):
    """If a request runs over 60 seconds: log where every thread is, so the cause can be found."""
    try:
        frames = sys._current_frames()
        lines = [f"--- {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {path} 60 সেকেন্ডের বেশি চলছে (v{APP_VERSION}) ---"]
        for ident, frame in frames.items():
            who = "আটকে থাকা অনুরোধ" if ident == thread_id else "অন্য থ্রেড"
            lines.append(f"[{who} {ident}]")
            lines.extend(line.rstrip() for line in traceback.format_stack(frame)[-12:])
        with open(HANG_LOG, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n\n")
    except Exception:
        pass


def log_error():
    """Log the full error details to the terminal and error_log.txt."""
    details = traceback.format_exc()
    print(details, file=sys.stderr)
    try:
        with open(ERROR_LOG, "a", encoding="utf-8") as f:
            f.write(f"--- {datetime.datetime.now():%Y-%m-%d %H:%M:%S} ---\n{details}\n")
    except OSError:
        pass


EXACT = {}          # Exact learned sentence → action (so one newly learned sentence isn't lost among many old examples)


def exact_key(text):
    return re.sub(r"\s+", " ", text.lower()).strip(" ?!.।,")


def build_exact(rows):
    EXACT.clear()
    EXACT.update({exact_key(t): i for t, i in rows})


def understand(text):
    known = EXACT.get(exact_key(text))
    if known and known in model.classes_ and (known in ACTIONS or known in CHAT_INTENTS or known in all_skills()):
        return known, 1.0
    probs = model.predict_proba([text])[0]
    best = probs.argmax()
    return model.classes_[best], float(probs[best])


def run_chain(full_text, confirmed=False, depth=0):
    """Run all of a message's tasks one after another (sequentially)."""
    LOCAL.full_text = full_text.strip()
    text = full_text.strip().lower()

    if re.fullmatch(r"\s*(?:self[\s-]?check|check everything|nijeke porikkha koro|sob thik ache kina dekho|নিজেকে পরীক্ষা করো|সব ঠিক আছে কি না দেখো)\s*[?.!]?\s*", text):
        return {"steps": [{"text": text, "reply": self_check_text(), "intent": None}]}

    # Colab: running notebooks, the queue, status
    try:
        colab_reply = colab_command(full_text)
    except Exception as error:
        log_error()
        colab_reply = T(f"Colab-এর কাজে সমস্যা: {error}", f"Colab problem: {error}")
    if colab_reply:
        return {"steps": [{"text": text, "reply": colab_reply, "intent": None, "label": "Colab"}]}

    # Contacts: "mone rekho Shin er instagram shin.k"
    saved_contact = contact_command(full_text)
    if saved_contact:
        return {"steps": [{"text": text, "reply": saved_contact, "intent": None, "label": T("পরিচিতজন", "Contact")}]}

    # Remember / forget facts about the user
    about_me = personal_command(full_text)
    if about_me:
        return {"steps": [{"text": text, "reply": about_me, "intent": None, "label": T("আপনার সম্পর্কে", "About you")}]}

    # Schedules: "every day at 9 am ...", and one-time reminders at a set time
    if re.fullmatch(r"\s*(?:schedules?|somoysuchi|shomoysuchi|সময়সূচি|সময়সূচী)\s*", text):
        return {"steps": [{"text": text, "reply": list_schedules_text(), "intent": None}]}
    plan = parse_schedule(full_text.strip())
    if plan:
        reply = plan["error"] if "error" in plan else schedule_reply(add_schedule(plan))
        return {"steps": [{"text": text, "reply": reply, "intent": None}]}
    once = one_time_reminder(full_text.strip())
    if once:
        return {"steps": [{"text": text, "reply": once, "intent": None, "label": T("রিমাইন্ডার", "Reminder")}]}

    # Teaching / viewing routines
    if re.match(r"^\s*(?:shikho|shekho|learn|শেখো|শিখো)\s*:", text):
        return {"steps": [{"text": text, "reply": teach_routine(full_text), "intent": None}]}
    if text in ("routine", "routines", "রুটিন"):
        return {"steps": [{"text": text, "reply": list_routines(), "intent": None}]}
    if text in ("skills", "skill", "দক্ষতা", "kaj gulo", "কাজগুলো"):
        return {"steps": [{"text": text, "reply": list_skills(), "intent": None}]}
    if re.match(IMAGE_PREFIX, text):
        prompt = re.sub(IMAGE_PREFIX, "", full_text.strip(), flags=re.IGNORECASE)
        try:
            reply, image = gemini_make_image(prompt)
            return {"steps": [{"text": prompt, "intent": None, "gemini": True, "reply": reply, "image": image}]}
        except Exception as error:
            log_error()
            return {"steps": [{"text": prompt, "intent": None, "reply": f"⚠️ {error}"}]}
    if re.match(GEMINI_PREFIX, text):
        question = re.sub(GEMINI_PREFIX, "", full_text.strip(), flags=re.IGNORECASE)
        try:
            return {"steps": [{"text": question, "intent": None, "gemini": True, "reply": gemini_chat(question)}]}
        except Exception as error:
            log_error()
            return {"steps": [{"text": question, "intent": None, "reply": f"⚠️ {error}"}]}

    # If it's a routine's name, replace it with its tasks
    saved = all_routines()
    for name, commands in saved.items():
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", commands.lower(), text)

    steps = [s.strip() for s in re.split(SEPARATORS, text) if s and s.strip()]
    steps = [piece for s in steps for piece in (split_and(s) if not DO_RE.match(s) else [s])]
    merged = []
    for i, s in enumerate(steps):                          # "open word and take a blank document": open Word only once
        opener = re.fullmatch(r"(?:open|kholo|khulo|go to)?\s*(?:windows\s+)?(?:settings?|সেটিংস)\s*(?:kholo|khulo|open|খোলো)?", s, re.I)
        if opener and i + 1 < len(steps) and settings_page_in("settings " + steps[i + 1]) and \
                settings_page_in("settings " + steps[i + 1])[0] != "ms-settings:":
            steps[i + 1] = "settings " + steps[i + 1]      # "open settings and go to apps" → straight to the Apps page
            continue
        bare = re.fullmatch(r"(?:open|kholo|khulo|start|launch)?\s*(word|excel|powerpoint|ppt|notepad)\s*(?:kholo|khulo|open|খোলো)?", s, re.I)
        if bare and i + 1 < len(steps) and (NEW_DOC_RE.search(steps[i + 1]) or OPEN_FILE_RE.search(steps[i + 1])):
            steps[i + 1] = f"{steps[i + 1]} in {bare.group(1)}"
            continue
        merged.append(s)
    steps = merged
    steps = [s for i, s in enumerate(steps)                # "open yt and play X": open YouTube once and play the song
             if not (i + 1 < len(steps) and re.fullmatch(r"(?:open|kholo|khulo|go to)?\s*(?:youtube|yt|ইউটিউব)(?:\.com)?\s*(?:kholo|khulo|open|খোলো)?", s, re.I)
                     and re.search(r"play|chalao|bajao|চালাও|বাজাও|song|gan", steps[i + 1], re.I))]
    results = []
    for i, step in enumerate(steps):
        try:
            simple = reopen_in_browser(step) or plan_step(original_words(step))   # "on chrome", "wait 3", "press ctrl+t" …
        except Exception as error:
            simple = T(f"পারলাম না: {error}", f"Couldn't: {error}")
        if simple:
            results.append({"text": step, "intent": None, "reply": simple})
            continue
        if is_reminder_text(step) and RELATIVE_TIME_RE.search(step.translate(BN_DIGITS)):
            intent, confidence = "set_reminder", 1.0         # "remind me in 10 minutes": always a reminder
        elif is_site_browser_rule(step) and not getattr(LOCAL, "rewritten", ""):
            intent, confidence = "site_browser", 1.0         # "yt sobsomoy edge e khulba"
        elif rule_intent(step):
            intent, confidence = rule_intent(step), 1.0       # Opening files, new documents, Settings pages, the camera
        elif PHONE_PLACE_RE.search(step.split(":", 1)[0]) and (is_call_command(step) or phone_action_hint(step)):
            intent, confidence = "phone_task", 1.0           # "phone e das ke call dao" (said on the PC)
        elif is_call_command(step):
            intent, confidence = "call_person", 1.0          # "lord ke call dao" — from WhatsApp on the PC
        elif DO_RE.match(step):
            intent, confidence = "screen_task", 1.0          # "do: …" — done by looking at the screen
        elif re.fullmatch(r"\s*(?:stop|thamo|থামো|ruko|রুকো|bas|বাস|cancel)\s*[.!]?\s*", step) and not VISION_STOP.is_set():
            VISION_STOP.set()
            results.append({"text": step, "intent": None, "reply": T("ঠিক আছে, থামলাম।", "Okay, stopped.")})
            continue
        elif DOMAIN_OPEN_RE.search(EMAIL_RE.sub(" ", step)):
            intent, confidence = "open_website", 1.0         # "open python.org": a direct address
        elif re.match(r"^([a-z_]{3,})\b", step) and re.match(r"^([a-z_]{3,})\b", step).group(1) in ACTIONS and "_" in step.split()[0]:
            intent, confidence = step.split()[0], 1.0        # Gemini step such as "open_chat ece lord"
        else:
            intent, confidence = understand(step)
        is_chat = intent in CHAT_INTENTS

        # 1) Confident action command: the own model does it (no internet needed)
        # With Gemini available: if not fully sure, or the sentence is long and complex, let Gemini understand it first
        online = bool(gemini_key()) and GEMINI_STATUS.get("state") != "offline"
        if online and recent_app() and intent not in CHAT_INTENTS and confidence < SURE_LIMIT and \
                any(r.get("intent") in ("open_app", "new_document", "open_file", "camera", "settings_page") for r in results):
            intent, confidence = "in_app", 1.0               # "open word and <this>": the rest happens inside that app
        doubtful = confidence < 0.999 and (confidence < SURE_LIMIT or len(step.split()) > 9)
        if not is_chat and confidence >= COMMAND_LIMIT and not (online and doubtful):
            clean = read_json(REWRITES_FILE, {}).get(step) if confidence >= 0.999 else None
            if clean:                                          # Do it the way Gemini explained earlier, even offline
                outer_text, LOCAL.full_text = LOCAL.full_text, clean
                outcome = execute(clean.lower(), intent, confidence, "own", depth, confirmed)
                LOCAL.full_text, outcome["text"] = outer_text, step
            else:
                outcome = execute(step, intent, confidence, "own", depth, confirmed)
            if "confirm" in outcome:
                return {"steps": results, "confirm": outcome["confirm"]}
            results.append(outcome)
            if i < len(steps) - 1:
                time.sleep(1.5)  # Give the previous app time to open so the order stays right
            continue

        # 2) Conversation or unsure: Gemini when online
        note = ""
        if gemini_key():
            try:
                gemini_intent, answer = gemini_converse(step)
                if gemini_intent == "__plan__":           # Gemini taught the steps of a new task
                    outcome = run_plan(step, answer, depth, confirmed)
                    if outcome.get("confirm"):
                        return {"steps": results, "confirm": outcome["confirm"]}
                    results.append(outcome)
                    continue
                if gemini_intent:
                    clean = getattr(LOCAL, "rewritten", "") or step
                    LOCAL.rewritten = ""
                    outer_text = LOCAL.full_text
                    # "koro", "app e kholo" — depends on the earlier conversation; learning such a sentence would cause wrong actions later
                    from_context = clean != step and added_words(step, clean)
                    if clean != step and len(step) < 200 and not from_context:
                        try:
                            saved = read_json(REWRITES_FILE, {})
                            saved[step] = clean
                            write_json(REWRITES_FILE, dict(list(saved.items())[-500:]))
                        except OSError:
                            log_error()
                    if clean != step:
                        LOCAL.full_text = clean                   # The action's parser sees the cleaned-up sentence
                    outcome = execute(clean.lower() if clean != step else step, gemini_intent, confidence, "gemini", depth, confirmed)
                    LOCAL.full_text = outer_text
                    outcome["text"] = step
                    if "confirm" in outcome:
                        return {"steps": results, "confirm": outcome["confirm"]}
                    results.append(outcome)
                    try:
                        if not outcome.get("failed") and not from_context and learn(step, gemini_intent):   # Learn only if it worked
                            train_in_background()
                            LOCAL.lang, saved_lang = "bn", getattr(LOCAL, "lang", "bn")
                            name_bn = all_intent_names().get(gemini_intent, gemini_intent)
                            LOCAL.lang = "en"
                            name_en = all_intent_names().get(gemini_intent, gemini_intent)
                            LOCAL.lang = saved_lang
                            notify("learned", ("নতুন কিছু শিখলাম", "Learned something new"),
                                   (f"'{step}' → {name_bn}", f"'{step}' → {name_en}"))
                    except OSError:
                        log_error()
                    continue
                if answer:
                    try:
                        save_conversation(step, answer)  # Keep it in memory for offline use
                        if not is_chat and learn(step, "chat"):
                            train_in_background()        # "This is conversation" — learned that too
                    except OSError:
                        log_error()
                    results.append({"text": step, "intent": None, "gemini": True, "reply": answer})
                    continue
            except Exception as error:
                log_error()
                if GEMINI_STATUS.get("state") != "offline" or "যোগাযোগ" not in str(error) and "reach" not in str(error):
                    note = f"\n⚠️ Gemini: {error}"      # Being offline is already shown by the indicator at the top, so don't repeat it

        # 3) Offline / Gemini unavailable: do as much as possible with the own model and memory
        if not is_chat and confidence >= CONFIDENCE_LIMIT:
            outcome = execute(step, intent, confidence, "own", depth, confirmed)
            if "confirm" in outcome:
                return {"steps": results, "confirm": outcome["confirm"]}
            results.append(outcome)
            continue
        mine = personal_answer(step)                      # Questions about the user: answer from stored facts
        if mine:
            results.append({"text": step, "intent": None, "reply": mine + note,
                            "memory": T("🔒 আপনার মনে রাখা তথ্য থেকে", "🔒 From what you asked me to remember")})
            continue
        remembered, score = memory_answer(step)
        if remembered:
            results.append({"text": step, "intent": None, "reply": remembered,
                            "memory": T(f"📴 অফলাইন: আগের Gemini কথাবার্তা থেকে ({round(score * 100)}% মিল)",
                                        f"📴 Offline: from past Gemini chats ({round(score * 100)}% match)")})
            continue
        if is_chat and intent in ACTIONS and confidence >= (0.5 if QUESTION_RE.search(step) else CONFIDENCE_LIMIT):
            results.append({"text": step, "intent": None, "reply": ACTIONS[intent](step) + note})
            continue
        with FILE_LOCK, open(UNKNOWN_FILE, "a", encoding="utf-8") as f:
            f.write(step + "\n")
        if looks_like_question(step, intent):            # A question: not the teaching box, honestly "haven't learned this yet"
            if gemini_key():
                tip = T("ইন্টারনেট ফিরলে Gemini দিয়ে উত্তর দিতে পারবো।", "I can answer with Gemini when the internet is back.")
            else:
                tip = T("Gemini key দিলে যেকোনো প্রশ্নের উত্তর দিতে পারবো (সেটিংস → Zoe ও Gemini)। "
                        "key ছাড়া আমি যা শিখেছি আর অন্যরা যা শিখিয়েছে, সেটুকু দিয়ে চলি, আর আপডেটের সাথে সাথে আরও শিখি।",
                        "With a Gemini key I can answer any question (Settings → Zoe & Gemini). "
                        "Without one, I use what I've learned and what others have taught me, and I keep learning with every update.")
            results.append({"text": step, "intent": None, "offline_unknown": True,
                            "reply": T("এটা আমি এখনো শিখিনি। ", "I haven't learned this one yet. ") + tip + note})
            continue
        results.append({"text": step, "intent": None, "unknown": True,
                        "reply": T(f"'{step}' বুঝিনি। কোন কাজটা বোঝাতে চেয়েছেন, নিচ থেকে বেছে দিন, শিখে নেবো।",
                                   f"I didn't understand '{step}'. Pick what you meant below and I'll learn it.") + note})
    return {"steps": results}


QUESTION_RE = re.compile(r"\?|？|^(what|why|how|who|where|when|which|is|are|can|does|do|explain|tell)\b|"
                         r"\b(ki|keno|kivabe|kemne|kothay|kokhon|ke|kon)\b|কী|কি\b|কেন|কিভাবে|কীভাবে|কোথায়|কখন|কে\b|কোন", re.I)


def looks_like_question(step, intent):
    return bool(QUESTION_RE.search(step))          # A new command ("lamp jalao") shows the teaching box


def execute(step, intent, confidence, source, depth, confirmed):
    """Do one task; ask for confirmation first for shutdown/restart."""
    if intent in NEEDS_CONFIRM and not confirmed:
        return {"confirm": {"question": T(*NEEDS_CONFIRM[intent]), "text": step}}
    LOCAL.failed = False
    try:
        skills = all_skills()
        if intent in ACTIONS:
            reply = ACTIONS[intent](step)
        elif intent in skills:
            reply = run_custom(skills[intent], depth)
        else:
            reply = failed(T("এই কাজটা মুছে ফেলা হয়েছে। ✗ চেপে নতুন করে শেখান।", "This skill was deleted. Press ✗ to teach it again."))
        if not LOCAL.failed:                       # Failed tasks aren't stored as habits or learning
            try:
                remember_habit(step, intent)
            except OSError:
                log_error()
            try:
                if source == "own" and setting("auto_learn") and confidence >= AUTO_LEARN_LIMIT and learn(step, intent):
                    train_in_background()
            except OSError:
                log_error()  # If commands.csv is open in another program, skip learning this time; the task doesn't stop
    except Exception as error:
        LOCAL.failed = True
        reply = T(f"'{step}' করতে গিয়ে সমস্যা: ", f"Problem doing '{step}': ") + str(error)
    return {"text": step, "intent": intent, "reply": reply, "failed": bool(LOCAL.failed),
            "label": all_intent_names().get(intent, intent),
            "confidence": T("Gemini বুঝিয়ে দিল", "via Gemini") if source == "gemini" else f"{round(confidence * 100)}%"}


def teach_and_run(text, intent):
    """Correcting a mistake: learn, retrain right away, then do the right task."""
    learn(text, intent, replace=True)
    train()
    result = run_chain(text)
    result["steps"].insert(0, {"text": text, "intent": None,
                               "reply": T(f"শিখে নিলাম! '{text}' মানে {all_intent_names().get(intent, intent)}।",
                                          f"Learned! '{text}' means {all_intent_names().get(intent, intent)}.")})
    return result


# ------------------------------------------------------------------
# The app window (browser-based, so Bangla text renders well)
# ------------------------------------------------------------------
ICON_192 = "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"
ICON_512 = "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"

LOGO_SVG = r"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">
  <defs>
    <radialGradient id="glow" cx="35%" cy="30%" r="80%">
      <stop offset="0" stop-color="#C9BEFF"/>
      <stop offset="0.45" stop-color="#A99BFF"/>
      <stop offset="0.8" stop-color="#E07FC0"/>
      <stop offset="1" stop-color="#FF8FB1"/>
    </radialGradient>
    <radialGradient id="aurora" cx="78%" cy="88%" r="55%">
      <stop offset="0" stop-color="#5EE6C9" stop-opacity="0.95"/>
      <stop offset="1" stop-color="#5EE6C9" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="shine" cx="32%" cy="24%" r="30%">
      <stop offset="0" stop-color="#FFFFFF" stop-opacity="0.55"/>
      <stop offset="1" stop-color="#FFFFFF" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <circle cx="64" cy="64" r="60" fill="url(#glow)"/>
  <circle cx="64" cy="64" r="60" fill="url(#aurora)"/>
  <circle cx="64" cy="64" r="60" fill="url(#shine)"/>
  <!-- Z drawn as a single sound-wave stroke -->
  <path d="M38 46 C46 36 54 36 61 44 S76 52 86 42 L44 84 H88" fill="none" stroke="#FFFFFF" stroke-width="10"
        stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="94" cy="36" r="5" fill="#FFFFFF"/>
</svg>"""

PAGE = r"""<!DOCTYPE html>
<html lang="bn"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__ASSISTANT_NAME__</title>
<link rel="icon" href="/logo.svg" type="image/svg+xml">
<link rel="manifest" href="/manifest.json">
<link rel="apple-touch-icon" href="/icon-192.png">
<meta name="theme-color" content="#16132B">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Baloo+Da+2:wght@500;600;700&family=Hind+Siliguri:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --ink: #16132B; --dusk: #1C1836; --surface: #241F42; --line: #342E5C;
    --mist: #EDEAF7; --muted: #A49FC4; --lilac: #A99BFF; --rose: #FF8FB1; --aurora: #5EE6C9;
    --amber: #FFC56B; --side: rgba(22,19,43,.72);
    --display: "Baloo Da 2", "Nirmala UI", "Segoe UI", sans-serif;
    --body: "Hind Siliguri", "Nirmala UI", "Segoe UI", sans-serif;
  }
  [data-theme="light"] {
    --ink: #F7F5FF; --dusk: #EFEBFF; --surface: #FFFFFF; --line: #DCD5F5;
    --mist: #1D1838; --muted: #6B6590; --lilac: #7563EE; --rose: #D9609A; --aurora: #12A386; --amber: #C2850F;
    --side: #EEEAFD;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body { margin: 0; display: flex; background: var(--ink); color: var(--mist);
         font: var(--fs, 16px)/1.6 var(--body);
         background-image: radial-gradient(900px 500px at 50% -10%, #2A2357 0%, transparent 70%); }
  [data-theme="light"] body { background-image: radial-gradient(900px 500px at 50% -10%, #E4DEFF 0%, transparent 70%); }
  button { font: inherit; color: inherit; }
  :focus-visible { outline: 2px solid var(--lilac); outline-offset: 2px; }

  /* ---------- chats sidebar ---------- */
  #side { width: 268px; flex: none; display: flex; flex-direction: column; background: var(--side);
          border-right: 1px solid var(--line); }
  .pane { flex: 1; min-width: 0; display: flex; flex-direction: column; }
  .side-top { padding: 14px 12px 8px; display: flex; flex-direction: column; gap: 8px; }
  #chatSearch { width: 100%; box-sizing: border-box; background: var(--ink); color: var(--mist); border: 1px solid var(--line);
                border-radius: 12px; padding: 8px 12px; font: inherit; font-size: 14px; }
  #chatSearch:focus-visible { outline: 2px solid var(--lilac); outline-offset: 1px; }
  #chatList .snippet { display: block; font-size: 12.5px; opacity: .72; margin-top: 2px; white-space: normal; }
  .check-row { display: grid; grid-template-columns: 26px 1fr; gap: 6px; padding: 8px 0; border-bottom: 1px solid var(--line); }
  .check-row .fix { font-size: 13px; opacity: .8; margin-top: 2px; }
  #newChat { width: 100%; display: flex; align-items: center; justify-content: center; gap: 8px; border: 1px solid var(--line);
             background: var(--surface); border-radius: 14px; padding: 10px; cursor: pointer; font-weight: 600; }
  #newChat:hover { border-color: var(--lilac); }
  #chatList { flex: 1; overflow-y: auto; padding: 4px 8px 12px; list-style: none; margin: 0; }
  .group { font-size: 12.5px; color: var(--muted); margin: 14px 10px 4px; }
  .item { position: relative; display: flex; align-items: center; border-radius: 12px; }
  .item > button.open { flex: 1; min-width: 0; text-align: left; border: 0; background: none; cursor: pointer;
                        padding: 8px 10px; border-radius: 12px; color: var(--mist); font-size: 14.5px;
                        white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .item:hover, .item:focus-within { background: var(--dusk); }
  .item.active { background: var(--surface); box-shadow: inset 3px 0 0 var(--lilac); }
  .item .act { display: none; border: 0; background: none; color: var(--muted); cursor: pointer; padding: 6px;
               border-radius: 8px; font-size: 13px; }
  .item .act:hover { color: var(--mist); background: var(--ink); }
  .item:hover .act, .item:focus-within .act, .item.active .act { display: block; }
  .item input { flex: 1; margin: 3px; background: var(--ink); color: var(--mist); border: 1px solid var(--lilac);
                border-radius: 10px; padding: 6px 8px; font: inherit; font-size: 14.5px; outline: none; }
  .empty-list { color: var(--muted); font-size: 13.5px; padding: 10px; }
  .side-bottom { border-top: 1px solid var(--line); padding: 8px; display: flex; flex-direction: column; gap: 2px; }
  .side-bottom button { display: flex; align-items: center; gap: 10px; border: 0; background: none; cursor: pointer;
                        padding: 9px 10px; border-radius: 12px; color: var(--muted); text-align: left; }
  .side-bottom button:hover { background: var(--dusk); color: var(--mist); }
  #menuBtn { display: none; }
  #scrim { display: none; }

  /* ---------- top bar ---------- */
  header { display: flex; align-items: center; gap: 12px; padding: 12px 18px; }
  .brand { display: flex; align-items: center; gap: 10px; flex: 1; min-width: 0; }
  .brand .orb { width: 34px; height: 34px; }
  .brand h1 { margin: 0; font: 600 24px/1 var(--display); letter-spacing: .2px; }
  #status { display: flex; align-items: center; gap: 6px; font-size: 13px; color: var(--muted); cursor: help;
            white-space: nowrap; }
  #status::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
  #status.online::before { background: var(--aurora); box-shadow: 0 0 10px var(--aurora); }
  #status.offline::before { background: var(--amber); }
  .switch { display: flex; background: var(--dusk); border: 1px solid var(--line); border-radius: 999px; padding: 3px; }
  .switch button { border: 0; background: none; padding: 3px 11px; border-radius: 999px; font-size: 13px;
                   color: var(--muted); cursor: pointer; }
  .switch button[aria-pressed="true"] { background: var(--surface); color: var(--mist); }
  .icon-btn { width: 34px; height: 34px; border-radius: 50%; border: 1px solid var(--line); background: var(--dusk);
              cursor: pointer; font-size: 15px; color: var(--muted); }
  .icon-btn:hover { color: var(--mist); border-color: var(--lilac); }

  /* ---------- the orb (logo, and Zoe's state) ---------- */
  .orb { display: block; border-radius: 50%; }
  body.busy .brand .orb, body.listening .brand .orb { animation: breathe 1.6s ease-in-out infinite; }
  body.listening .brand .orb { animation-duration: .9s; }
  @keyframes breathe { 50% { transform: scale(1.12); filter: drop-shadow(0 0 12px rgba(169,155,255,.8)); } }

  /* ---------- conversation ---------- */
  main { flex: 1; overflow-y: auto; scroll-behavior: smooth; }
  #log { max-width: 760px; margin: 0 auto; padding: 8px 18px 24px; display: flex; flex-direction: column; gap: 14px; }
  .msg { max-width: 82%; white-space: pre-wrap; overflow-wrap: anywhere; }
  .me { align-self: flex-end; background: var(--lilac); color: var(--ink); padding: 9px 15px;
        border-radius: 20px 20px 6px 20px; font-weight: 500; }
  .bot { align-self: flex-start; background: var(--surface); padding: 11px 16px; border-radius: 6px 20px 20px 20px; }
  .bot.gemini { box-shadow: inset 3px 0 0 var(--rose); }
  .bot.notice { background: none; color: var(--muted); padding: 0 4px; font-size: 14px; }
  .wait { color: var(--muted); }
  .dots span { display: inline-block; width: 6px; height: 6px; margin-right: 4px; border-radius: 50%; background: var(--lilac);
               animation: hop 1s infinite ease-in-out; }
  .dots span:nth-child(2) { animation-delay: .15s; } .dots span:nth-child(3) { animation-delay: .3s; }
  @keyframes hop { 40% { transform: translateY(-4px); opacity: .5; } }
  .pic { display: block; max-width: 100%; max-height: 380px; border-radius: 14px; margin-top: 8px; }
  .me .pic { max-width: min(100%, 300px); max-height: 260px; object-fit: cover; }
  .meta { display: flex; align-items: center; gap: 6px; margin-top: 8px; font-size: 12.5px; color: var(--muted); flex-wrap: wrap; }
  .meta .chipbtn { border: 1px solid var(--line); background: none; border-radius: 999px; padding: 1px 9px;
                   cursor: pointer; color: var(--muted); }
  .meta .chipbtn:hover { color: var(--mist); border-color: var(--lilac); }
  .bot .meta { opacity: .75; } .bot:hover .meta, .bot:focus-within .meta { opacity: 1; }

  /* ---------- teaching panel ---------- */
  .teach { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
  .teach select, .newskill input, .newskill select, .newskill textarea {
    background: var(--ink); color: var(--mist); border: 1px solid var(--line); border-radius: 10px;
    padding: 7px 10px; font: inherit; font-size: 14px; }
  .teach > select { flex: 1; min-width: 180px; }
  .primary { border: 0; border-radius: 10px; padding: 7px 16px; background: var(--lilac); color: var(--ink);
             font-weight: 600; cursor: pointer; }
  .newskill { display: flex; flex-direction: column; gap: 8px; width: 100%; }

  /* ---------- empty state ---------- */
  #hero { max-width: 560px; margin: 0 auto; padding: 9vh 18px 12px; text-align: center; }
  #hero .orb { width: 112px; height: 112px; margin: 0 auto 18px;
               filter: drop-shadow(0 12px 40px rgba(169,155,255,.45)); }
  #hero h2 { margin: 0; font: 700 34px/1.2 var(--display); }
  #hero p { margin: 6px 0 22px; color: var(--muted); }
  .examples { display: flex; flex-direction: column; gap: 8px; align-items: stretch; }
  .examples button { text-align: left; border: 1px solid var(--line); background: var(--dusk); border-radius: 14px;
                     padding: 10px 14px; cursor: pointer; color: var(--mist); }
  .examples button:hover { border-color: var(--lilac); background: var(--surface); }
  body.chatting #hero { display: none; }

  /* ---------- credit ---------- */
  .credit { margin: 26px 0 0; font-size: 13.5px; color: var(--muted); }
  .maker { display: inline-block; font: 600 16px/1 var(--display); color: var(--lilac);
           transition: opacity .35s ease, transform .35s ease; }
  .maker.swap { opacity: 0; transform: translateY(4px); }
  .helpfoot { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .helpfoot .credit { margin: 0; }

  /* ---------- bell + notifications ---------- */
  #bell { position: relative; }
  #badge { position: absolute; top: -4px; right: -4px; min-width: 18px; height: 18px; padding: 0 5px; border-radius: 999px;
           background: var(--rose); color: #fff; font-size: 11px; line-height: 18px; text-align: center; font-weight: 600; }
  #badge:empty { display: none; }
  #notifs { position: fixed; top: 58px; right: 14px; width: min(380px, calc(100vw - 28px)); max-height: 70vh; overflow-y: auto;
            background: var(--dusk); border: 1px solid var(--line); border-radius: 18px; padding: 14px; z-index: 7;
            box-shadow: 0 18px 50px rgba(5,3,20,.45); display: none; }
  #notifs.open { display: block; }
  .panel-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
  .panel-head h3 { margin: 0; font: 600 19px/1.2 var(--display); }
  .link { border: 0; background: none; color: var(--lilac); cursor: pointer; font-size: 13.5px; padding: 4px; }
  .sub { font-size: 12.5px; color: var(--muted); margin: 12px 2px 6px; }
  .note-row { display: flex; gap: 10px; padding: 9px 8px; border-radius: 12px; align-items: flex-start; }
  .note-row:hover { background: var(--surface); }
  .note-row .ic { width: 28px; height: 28px; flex: none; border-radius: 50%; display: grid; place-items: center;
                  background: var(--surface); font-size: 14px; }
  .note-row.unread .ic { box-shadow: 0 0 0 2px var(--rose); }
  .note-row .body { flex: 1; min-width: 0; font-size: 14px; }
  .note-row .body b { display: block; font-weight: 600; }
  .note-row .when { font-size: 12px; color: var(--muted); }
  .note-row .x { border: 0; background: none; color: var(--muted); cursor: pointer; padding: 2px 6px; border-radius: 8px; }
  .note-row .x:hover { color: var(--mist); background: var(--ink); }
  .muted { color: var(--muted); font-size: 14px; padding: 6px 8px; }

  /* ---------- toasts ---------- */
  #toasts { position: fixed; right: 16px; bottom: 96px; display: flex; flex-direction: column; gap: 8px; z-index: 9; }
  .toast { width: min(340px, calc(100vw - 32px)); background: var(--surface); border: 1px solid var(--line);
           border-left: 3px solid var(--rose); border-radius: 14px; padding: 10px 14px; font-size: 14px;
           box-shadow: 0 12px 30px rgba(5,3,20,.35); animation: toastIn .25s ease; }
  .toast b { display: block; }
  @keyframes toastIn { from { opacity: 0; transform: translateY(8px); } }

  /* ---------- settings ---------- */
  .modal { position: fixed; inset: 0; background: rgba(10,8,25,.6); display: none; align-items: center; justify-content: center;
           padding: 18px; z-index: 8; }
  .modal.open { display: flex; }
  .sheet { background: var(--dusk); border: 1px solid var(--line); border-radius: 22px; width: min(860px, 100%);
           height: min(620px, 100%); display: flex; overflow: hidden; }
  .tabs { width: 210px; flex: none; padding: 16px 10px; border-right: 1px solid var(--line); display: flex; flex-direction: column; gap: 2px; }
  .tabs h3 { margin: 0 10px 10px; font: 600 20px/1.2 var(--display); }
  .tabs button { border: 0; background: none; text-align: left; padding: 9px 12px; border-radius: 12px; cursor: pointer; color: var(--muted); }
  .tabs button:hover { color: var(--mist); background: var(--surface); }
  .tabs button[aria-selected="true"] { background: var(--surface); color: var(--mist); box-shadow: inset 3px 0 0 var(--lilac); }
  .tab-body { flex: 1; min-width: 0; overflow-y: auto; padding: 18px 24px 24px; position: relative; }
  .tab-body h4 { margin: 0 0 4px; font: 600 22px/1.3 var(--display); }
  .tab-body .lead { margin: 0 0 16px; color: var(--muted); font-size: 14px; }
  .close-x { position: absolute; top: 14px; right: 14px; }
  .row { display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 13px 0; border-bottom: 1px solid var(--line); }
  .row:last-child { border-bottom: 0; }
  .row .lbl { min-width: 0; } .row .lbl b { display: block; font-weight: 500; } .row .lbl span { font-size: 13px; color: var(--muted); }
  .ctl { display: flex; align-items: center; gap: 8px; flex: none; flex-wrap: wrap; justify-content: flex-end; }
  .ctl input[type=text], .ctl input[type=password], .ctl select { background: var(--ink); color: var(--mist); border: 1px solid var(--line);
         border-radius: 10px; padding: 7px 10px; font: inherit; font-size: 14px; width: 210px; max-width: 100%; }
  .toggle { width: 44px; height: 26px; border-radius: 999px; border: 1px solid var(--line); background: var(--ink); cursor: pointer;
            position: relative; padding: 0; flex: none; }
  .toggle::after { content: ""; position: absolute; top: 3px; left: 3px; width: 18px; height: 18px; border-radius: 50%;
                   background: var(--muted); transition: transform .15s ease, background .15s ease; }
  .toggle[aria-checked="true"] { background: var(--lilac); border-color: var(--lilac); }
  .toggle[aria-checked="true"]::after { transform: translateX(18px); background: #fff; }
  .seg { display: inline-flex; background: var(--ink); border: 1px solid var(--line); border-radius: 999px; padding: 3px; }
  .seg button { border: 0; background: none; padding: 4px 12px; border-radius: 999px; cursor: pointer; color: var(--muted); font-size: 14px; }
  .seg button[aria-pressed="true"] { background: var(--surface); color: var(--mist); }
  .ghost { border: 1px solid var(--line); background: none; border-radius: 10px; padding: 7px 14px; cursor: pointer; color: var(--mist); }
  .ghost:hover { border-color: var(--lilac); }
  .danger { border-color: rgba(255,120,140,.45); color: #FF9DAE; }
  [data-theme="light"] .danger { color: #C2334F; }
  .danger:hover { border-color: #FF7A8F; }
  .saved { font-size: 13px; color: var(--aurora); }
  .item-row { display: flex; align-items: center; gap: 10px; padding: 10px 12px; border: 1px solid var(--line); border-radius: 14px;
              margin-bottom: 8px; background: var(--ink); }
  .item-row .body { flex: 1; min-width: 0; font-size: 14px; overflow-wrap: anywhere; }
  .item-row .body b { display: block; font-weight: 600; }
  .item-row .body span { color: var(--muted); }
  .about-hero { display: flex; align-items: center; gap: 18px; margin-bottom: 18px; }
  .about-hero img { width: 84px; height: 84px; }
  .about-hero h4 { font-size: 30px; }
  .stats { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 10px; margin: 8px 0 18px; }
  .stat { background: var(--ink); border: 1px solid var(--line); border-radius: 14px; padding: 12px 14px; }
  .stat strong { display: block; font: 700 26px/1.1 var(--display); color: var(--lilac); }
  .stat span { font-size: 13px; color: var(--muted); }
  .path { font-size: 13px; color: var(--muted); overflow-wrap: anywhere; }
  @media (max-width: 700px) {
    .sheet { flex-direction: column; height: 100%; }
    .tabs { width: auto; flex-direction: row; overflow-x: auto; border-right: 0; border-bottom: 1px solid var(--line); padding: 10px; }
    .tabs h3 { display: none; } .tabs button { white-space: nowrap; }
    .row { flex-direction: column; align-items: flex-start; } .ctl { justify-content: flex-start; }
  }

  /* ---------- help ---------- */
  /* ---------- First-run welcome screen ---------- */
  #welcome { position: fixed; inset: 0; background: rgba(10,8,25,.72); display: none; align-items: center; justify-content: center;
             padding: 18px; z-index: 9; }
  #welcome.open { display: flex; }
  #welcome .card { position: relative; background: var(--dusk); border: 1px solid var(--line); border-radius: 24px; width: min(520px, 100%);
                   max-height: 100%; overflow: auto; padding: 30px 30px 22px; text-align: center; }
  #welcome .orb { width: 76px; height: 76px; margin: 0 auto 10px; }
  #welcome h2 { font-family: 'Baloo Da 2', sans-serif; font-size: 26px; margin: 0 0 4px; color: var(--mist); }
  #welcome .lead { color: var(--haze, #BDB5E8); margin: 0 0 18px; font-size: 15px; }
  #welcome ol { text-align: left; margin: 0 0 14px; padding-left: 22px; font-size: 14.5px; line-height: 1.6; }
  #welcome ol li { margin: 4px 0; }
  #welcome .get { display: inline-flex; gap: 8px; align-items: center; justify-content: center; width: 100%; padding: 12px 16px;
                  border-radius: 14px; border: 1px solid var(--lilac); background: transparent; color: var(--mist); font: inherit;
                  font-size: 15.5px; font-weight: 600; cursor: pointer; margin-bottom: 14px; }
  #welcome .get:hover { background: rgba(169,155,255,.12); }
  #welcome .keyrow { display: flex; gap: 8px; }
  #welcome .keyrow input { flex: 1; min-width: 0; background: var(--ink); color: var(--mist); border: 1px solid var(--line);
                           border-radius: 12px; padding: 11px 12px; font: inherit; font-size: 14.5px; }
  #welcome .keyrow input:focus-visible { outline: 2px solid var(--lilac); outline-offset: 1px; }
  #welcome .go { width: 100%; margin-top: 10px; padding: 12px; font-size: 15.5px; }
  #welcome .msg { min-height: 22px; margin: 10px 0 2px; font-size: 14px; }
  #welcome .msg.ok { color: var(--aurora); } #welcome .msg.bad { color: var(--rose); }
  #welcome .later { background: none; border: 0; color: var(--haze, #BDB5E8); font: inherit; font-size: 13.5px; cursor: pointer;
                    text-decoration: underline; text-underline-offset: 3px; }
  #welcome .private { font-size: 12.5px; color: var(--haze, #BDB5E8); margin: 12px 0 0; opacity: .85; }
  #welcome .wlang { position: absolute; top: 14px; right: 14px; display: flex; gap: 2px; border: 1px solid var(--line);
                    border-radius: 999px; padding: 2px; }
  #welcome .wlang button { background: none; border: 0; color: var(--mist); font: inherit; font-size: 12.5px; padding: 3px 10px;
                           border-radius: 999px; cursor: pointer; }
  #welcome .wlang button.on { background: var(--surface); }
  #help { position: fixed; inset: 0; background: rgba(10,8,25,.6); display: none; align-items: center;
          justify-content: center; padding: 18px; z-index: 5; }
  #help.open { display: flex; }
  #help .card { background: var(--dusk); border: 1px solid var(--line); border-radius: 20px; padding: 22px 24px;
                max-width: 520px; width: 100%; }
  #help h3 { margin: 0 0 10px; font: 600 22px/1.3 var(--display); }
  #help ul { margin: 0 0 16px; padding-left: 20px; } #help li { margin: 6px 0; }
  #help code { background: var(--ink); border-radius: 6px; padding: 1px 6px; font-size: 14px; }

  /* ---------- composer ---------- */
  footer { padding: 6px 18px 18px; }
  .dock { max-width: 760px; margin: 0 auto; }
  #chipsTitle { font-size: 12.5px; color: var(--muted); margin: 0 6px 6px; }
  #chips { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
  #chips:empty { display: none; }
  .chip { border: 1px solid var(--line); background: none; border-radius: 999px; padding: 4px 12px; cursor: pointer;
          font-size: 14px; color: var(--mist); }
  .chip:hover { border-color: var(--lilac); }
  form { display: flex; align-items: flex-end; gap: 6px; background: var(--dusk); border: 1px solid var(--line);
         border-radius: 26px; padding: 6px; }
  form:focus-within { border-color: #5A50A0; }
  #t { flex: 1; min-width: 0; border: 0; background: none; color: var(--mist); font: inherit; font-size: inherit;
       padding: 9px 6px; outline: none; resize: none; max-height: 160px; line-height: 1.5; }
  #t::placeholder { color: #7F79A6; }
  .tool { width: 40px; height: 40px; flex: none; border: 0; border-radius: 50%; background: none; cursor: pointer;
          color: var(--muted); font-size: 17px; }
  .tool:hover { background: var(--surface); color: var(--mist); }
  #lang { width: auto; padding: 0 10px; border-radius: 999px; font-size: 13px; }
  #mic { width: 44px; height: 44px; flex: none; border: 0; border-radius: 50%; cursor: pointer; font-size: 18px;
         background: radial-gradient(circle at 35% 30%, #C9BEFF, var(--lilac) 45%, var(--rose)); color: var(--ink); }
  #mic.on { animation: breathe .9s ease-in-out infinite; }
  #sendBtn { height: 44px; flex: none; border: 0; border-radius: 999px; padding: 0 18px; background: var(--mist);
             color: var(--ink); font-weight: 600; cursor: pointer; }

  @media (max-width: 820px) {
    #side { position: fixed; z-index: 6; inset: 0 auto 0 0; transform: translateX(-100%); transition: transform .2s ease;
            background: var(--dusk); }
    body.side-open #side { transform: none; }
    body.side-open #scrim { display: block; position: fixed; inset: 0; z-index: 5; background: rgba(10,8,25,.55); }
    #menuBtn { display: block; }
  }
  @media (max-width: 560px) {
    header { padding: 10px 12px; } #status span { display: none; }
    #log { padding: 6px 12px 18px; } footer { padding: 6px 10px 12px; }
    .msg { max-width: 92%; } #sendBtn { padding: 0 14px; }
  }
  @media (prefers-reduced-motion: reduce) { *, *::before { animation: none !important; scroll-behavior: auto !important; } }
</style></head>
<body>
<aside id="side" aria-label="Chats">
  <div class="side-top"><button type="button" id="newChat"></button>
    <input type="search" id="chatSearch" autocomplete="off" spellcheck="false"></div>
  <ul id="chatList"></ul>
  <div class="side-bottom">
    <button type="button" id="sideSettings">⚙ <span></span></button>
    <button type="button" id="sideAbout">ℹ <span></span></button>
  </div>
</aside>
<div id="scrim"></div>
<div class="pane">
<header>
  <button type="button" class="icon-btn" id="menuBtn" aria-controls="side">☰</button>
  <div class="brand"><img class="orb" src="/logo.svg" alt=""><h1 id="title">__ASSISTANT_NAME__</h1></div>
  <div id="status"><span id="statusText"></span></div>
  <div class="switch" role="group" aria-label="Language">
    <button type="button" data-ui="bn">বাংলা</button><button type="button" data-ui="en">English</button>
  </div>
  <button type="button" class="icon-btn" id="bell" aria-haspopup="dialog">🔔<span id="badge"></span></button>
  <button type="button" class="icon-btn" id="settingsBtn" aria-haspopup="dialog">⚙</button>
  <button type="button" class="icon-btn" id="helpBtn" aria-haspopup="dialog">?</button>
</header>

<main id="scroller">
  <section id="hero">
    <img class="orb" src="/logo.svg" alt="">
    <h2 id="heroTitle"></h2>
    <p id="heroSub"></p>
    <div class="examples" id="examples"></div>
    <p class="credit"><span class="creditLabel"></span> <span class="maker"></span></p>
  </section>
  <div id="log" aria-live="polite"></div>
</main>

<footer><div class="dock">
  <div id="chipsTitle" hidden></div>
  <div id="chips"></div>
  <form id="f">
    <button type="button" class="tool" id="attach">📎</button>
    <input type="file" id="picker" accept="image/*" hidden>
    <textarea id="t" rows="1" autocomplete="off" autofocus></textarea>
    <button type="button" class="tool" id="lang"></button>
    <button type="button" id="mic">🎤</button>
    <button id="sendBtn"></button>
  </form>
</div></footer>
</div>

<div id="notifs" role="dialog" aria-modal="false"></div>
<div id="toasts" aria-live="polite"></div>
<div class="modal" id="settings" role="dialog" aria-modal="true">
  <div class="sheet">
    <nav class="tabs" id="tabs"></nav>
    <div class="tab-body"><button type="button" class="icon-btn close-x" id="settingsClose">✕</button><div id="tabBody"></div></div>
  </div>
</div>
<div id="welcome" role="dialog" aria-modal="true" aria-labelledby="wTitle"><div class="card" id="wCard"></div></div>
<div id="help" role="dialog" aria-modal="true"><div class="card">
  <h3 id="helpTitle"></h3><ul id="helpList"></ul>
  <div class="helpfoot">
    <button type="button" class="primary" id="helpClose"></button>
    <p class="credit"><span class="creditLabel"></span> <span class="maker"></span></p>
  </div>
</div></div>

<script>
// ---------- Text in both languages ----------
const NAME = '__ASSISTANT_NAME__';
const MAKERS = __CREATOR_NAMES__;
const TEXT = {
  bn: {
    heroTitle: `হাই, আমি ${NAME}`, heroSub: 'কাজের কথা বলুন, বা যেকোনো কিছু জিজ্ঞেস করুন।',
    examples: ['notepad kholo tarpor youtube e gaan bajao', '১০ মিনিট পর পানি খাওয়ার কথা মনে করিয়ে দিও',
               'chobi banao: বৃষ্টির দিনে ঢাকার রিকশা', 'ব্ল্যাক হোল সহজ করে বুঝিয়ে বলো'],
    send: 'পাঠান', placeholder: `${NAME}-কে কিছু বলুন...`,
    micTitle: 'মুখে বলুন (Ctrl+Space)', attachTitle: 'ছবি দিয়ে প্রশ্ন করুন',
    voiceLangTitle: 'কোন ভাষায় মুখে বলবেন', voiceBn: 'বাং', voiceEn: 'EN',
    helpBtn: 'কীভাবে ব্যবহার করবেন', helpTitle: `${NAME}-কে যা বলতে পারেন`, helpClose: 'বুঝেছি',
    help: ['একসাথে কয়েকটা কাজ: <code>notepad kholo tarpor volume komao</code>',
           'ভুল বুঝলে উত্তরের নিচে <b>ভুল</b> চেপে ঠিক কাজটা শিখিয়ে দিন। তালিকায় না থাকলে "নতুন ধরনের কাজ" বানান।',
           'রুটিন শেখাতে: <code>shikho: kaj shuru = chrome kholo tarpor gmail kholo</code>, তারপর শুধু <code>kaj shuru</code>',
           '🎤 মুখে বলুন (Ctrl+Space)। পাশের বোতামে মুখে বলার ভাষা বদলান।',
           '📎 ছবি দিয়ে প্রশ্ন করুন। ছবি বানাতে: <code>chobi banao: ...</code>',
           'ইন্টারনেট থাকলে কথাবার্তা Gemini দিয়ে হয়; না থাকলে আগের কথাবার্তা মনে রেখে উত্তর দিই।',
           'সব রুটিন দেখতে <code>routine</code>, নিজের বানানো কাজ দেখতে <code>skills</code>'],
    understood: 'বুঝেছি', right: 'ঠিক', wrongBtn: 'ভুল', remember: 'ঠিক আছে, মনে রাখো', remembered: 'মনে রাখলাম',
    wrong: 'ভুল বুঝেছো, শিখিয়ে দিই', listen: 'শুনুন',
    whatIsIt: 'ঠিক কাজটা কী?', newKind: '➕ নতুন ধরনের কাজ...', teach: 'শেখাও',
    skillName: 'কাজের নাম (যেমন: WhatsApp খোলা)',
    hint_open_path: 'পুরো ঠিকানা, যেমন C:\\Program Files\\...\\app.exe, বা whatsapp:',
    hint_open_url: 'ওয়েবসাইটের ঠিকানা, যেমন chat.openai.com',
    hint_hotkey: 'কী-গুলো + দিয়ে, যেমন ctrl+shift+esc বা win+d',
    hint_commands: 'কমান্ডগুলো, যেমন chrome kholo tarpor volume komao',
    hint_reply: 'উত্তর লিখুন। একাধিক হলে | দিয়ে আলাদা করুন, যেমন: এই তো চলছে! | ভালো আছি, তুমি?',
    examplesBox: 'আর যেভাবে বলেন (ঐচ্ছিক, প্রতি লাইনে একটা)',
    asking: 'Gemini-কে জিজ্ঞেস করছি', looking: 'ছবিটা দেখছি', whatInPic: 'এই ছবিতে কী আছে?',
    noConn: 'অ্যাপের সাথে যোগাযোগ হচ্ছে না। Terminal-এ app.py চালু আছে কি না দেখুন।',
    cancelled: 'ঠিক আছে, বাতিল করলাম।', usually: 'এই সময়ে আপনি সাধারণত:',
    noVoice: 'এই ব্রাউজারে ভয়েস চলে না। Microsoft Edge দিয়ে খুলুন।',
    micDenied: 'মাইকের অনুমতি নেই। ঠিকানার পাশের 🔒 থেকে Microphone → Allow করুন।',
    voiceNet: 'ভয়েস বোঝার জন্য ইন্টারনেট লাগে। সংযোগ দেখুন।', voiceErr: 'ভয়েসে সমস্যা: ',
    cantPlay: 'শোনানো গেল না: ', badFile: 'ফাইল পড়া যায়নি',
    badImage: 'এটা ছবি নয়, বা এই ধরনের ছবি খোলা যায় না। JPG বা PNG দিন।',
    stOnline: 'Gemini সংযুক্ত', stOffline: 'অফলাইন', stNokey: 'Gemini বন্ধ', stUnknown: 'যাচাই হচ্ছে',
    stMemory: 'স্মৃতিতে কথাবার্তা', stModel: 'মডেল', credit: 'তৈরি করেছেন',
    newChat: '＋ নতুন চ্যাট', chats: 'চ্যাটগুলো', today: 'আজ', yesterday: 'গতকাল', earlier: 'আগের',
    noChats: 'এখনো কোনো চ্যাট নেই। কিছু লিখলেই নতুন চ্যাট শুরু হবে।', rename: 'নাম বদলান', del: 'মুছুন',
    confirmDelete: 'এই চ্যাটটা মুছে ফেলবো? এটা আর ফেরত আনা যাবে না।', menu: 'চ্যাটগুলো দেখুন',
  },
  en: {
    heroTitle: `Hi, I'm ${NAME}`, heroSub: 'Tell me what to do, or ask me anything.',
    examples: ['open notepad then play lofi on youtube', 'remind me in 10 minutes to drink water',
               'image: rickshaws on a rainy Dhaka street', 'explain black holes simply'],
    send: 'Send', placeholder: `Say something to ${NAME}...`,
    micTitle: 'Speak (Ctrl+Space)', attachTitle: 'Ask about an image',
    voiceLangTitle: 'Which language you will speak', voiceBn: 'BN', voiceEn: 'EN',
    helpBtn: 'How to use', helpTitle: `Things you can tell ${NAME}`, helpClose: 'Got it',
    help: ['Several tasks at once: <code>open notepad then volume down</code>',
           'If I get it wrong, press <b>Wrong</b> under my reply and pick the right task. Not in the list? Create a new kind of task.',
           'Teach a routine: <code>shikho: start work = open chrome then open gmail</code>, then just say <code>start work</code>',
           '🎤 Speak (Ctrl+Space). The button beside it sets the language you speak.',
           '📎 Ask about an image. Make an image: <code>image: ...</code>',
           'Online, conversations go through Gemini; offline, I answer from what I remember.',
           'See routines with <code>routine</code> and your own tasks with <code>skills</code>'],
    understood: 'Understood', right: 'Right', wrongBtn: 'Wrong', remember: 'Correct, remember it', remembered: 'Remembered',
    wrong: 'Wrong, let me teach you', listen: 'Listen',
    whatIsIt: 'What did you mean?', newKind: '➕ A new kind of task...', teach: 'Teach',
    skillName: 'Task name (e.g. Open WhatsApp)',
    hint_open_path: 'Full path, e.g. C:\\Program Files\\...\\app.exe, or whatsapp:',
    hint_open_url: 'Website address, e.g. chat.openai.com',
    hint_hotkey: 'Keys joined with +, e.g. ctrl+shift+esc or win+d',
    hint_commands: 'Commands, e.g. open chrome then volume down',
    hint_reply: 'Your reply. Separate several with |, e.g. All good! | I\'m fine, you?',
    examplesBox: 'Other ways you say it (optional, one per line)',
    asking: 'Asking Gemini', looking: 'Looking at the image', whatInPic: 'What is in this image?',
    noConn: 'Can\'t reach the app. Check that app.py is running in Terminal.',
    cancelled: 'OK, cancelled.', usually: 'Around this time you usually:',
    noVoice: 'Voice doesn\'t work in this browser. Open it in Microsoft Edge.',
    micDenied: 'Microphone permission is off. Click 🔒 next to the address → Microphone → Allow.',
    voiceNet: 'Voice recognition needs internet. Check your connection.', voiceErr: 'Voice problem: ',
    cantPlay: 'Couldn\'t play: ', badFile: 'Couldn\'t read the file',
    badImage: 'Not an image, or this type can\'t be opened. Use JPG or PNG.',
    stOnline: 'Gemini connected', stOffline: 'Offline', stNokey: 'Gemini off', stUnknown: 'Checking',
    stMemory: 'conversations remembered', stModel: 'model', credit: 'Built by',
    newChat: '＋ New chat', chats: 'Chats', today: 'Today', yesterday: 'Yesterday', earlier: 'Earlier',
    noChats: 'No chats yet. Type something to start one.', rename: 'Rename', del: 'Delete',
    confirmDelete: 'Delete this chat? It can\'t be brought back.', menu: 'Show chats',
  },
};
function store(k, v) { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } }
let UI = store('uilang') || 'bn';
const L = k => TEXT[UI][k];
const $ = id => document.getElementById(id);
const log = $('log'), input = $('t'), scroller = $('scroller');
let INTENTS = {}, TYPES = {}, pending = 0;
let currentChat = null, CHATS = [];

function applyLanguage() {
  document.documentElement.lang = UI;
  document.querySelectorAll('.switch button').forEach(b => b.setAttribute('aria-pressed', b.dataset.ui === UI));
  $('heroTitle').textContent = L('heroTitle'); $('heroSub').textContent = L('heroSub');
  $('examples').innerHTML = '';
  L('examples').forEach(t => {
    const b = document.createElement('button'); b.type = 'button'; b.textContent = t;
    b.onclick = () => { add(t, 'me'); send(t, false); };
    $('examples').appendChild(b);
  });
  $('sendBtn').textContent = L('send'); input.placeholder = L('placeholder');
  $('mic').title = L('micTitle'); $('mic').setAttribute('aria-label', L('micTitle'));
  $('attach').title = L('attachTitle'); $('attach').setAttribute('aria-label', L('attachTitle'));
  $('lang').title = L('voiceLangTitle');
  $('helpBtn').title = L('helpBtn'); $('helpBtn').setAttribute('aria-label', L('helpBtn'));
  $('helpTitle').textContent = L('helpTitle'); $('helpClose').textContent = L('helpClose');
  $('helpList').innerHTML = L('help').map(h => `<li>${h}</li>`).join('');
  $('chipsTitle').textContent = L('usually');
  document.querySelectorAll('.creditLabel').forEach(e => e.textContent = L('credit'));
  $('sideSettings').querySelector('span').textContent = L('settings');
  $('sideAbout').querySelector('span').textContent = L('about');
  $('bell').title = L('notifications'); $('bell').setAttribute('aria-label', L('notifications'));
  $('settingsBtn').title = L('settings'); $('settingsBtn').setAttribute('aria-label', L('settings'));
  $('settingsClose').title = L('close'); $('settingsClose').setAttribute('aria-label', L('close'));
  $('newChat').textContent = L('newChat'); $('menuBtn').title = L('menu'); $('menuBtn').setAttribute('aria-label', L('menu'));
  renderChatList();
  showVoiceLang(); loadIntents(); loadStatus(); loadChips();
  if ($('welcome').classList.contains('open') && !NEWS.shown) renderWelcome();
  $('chatSearch').placeholder = '🔍 ' + L('searchChats'); $('chatSearch').setAttribute('aria-label', L('searchChats'));
}
// ---------- First run: ask for the Gemini key ----------
const AI_STUDIO = 'https://aistudio.google.com/app/apikey';
let welcomeKey = '';
function renderWelcome() {
  const card = $('wCard'); card.replaceChildren();
  const msg = el('p', {class: 'msg', role: 'status'});
  const keyIn = el('input', {type: 'password', id: 'wKey', placeholder: L('wPlaceholder'), autocomplete: 'off', spellcheck: 'false',
                             'aria-label': L('wPlaceholder')});
  keyIn.value = welcomeKey; keyIn.oninput = () => { welcomeKey = keyIn.value; };
  const ol = el('ol'); L('wSteps').forEach(t => ol.append(el('li', {text: t})));
  const go = el('button', {type: 'button', class: 'primary go', text: L('wGo')});
  const finish = async () => { await post('/settings', {changes: {onboarded: true}}); $('welcome').classList.remove('open'); $('t').focus(); };
  go.onclick = async () => {
    const key = keyIn.value.replace(/\s+/g, '');
    if (!key) { msg.className = 'msg bad'; msg.textContent = L('wEmpty'); keyIn.focus(); return; }
    go.disabled = true; msg.className = 'msg'; msg.textContent = L('wChecking');
    await post('/settings/key', {key});
    const r = await post('/gemini/test', {});
    go.disabled = false; loadStatus();
    if (r.ok) { msg.className = 'msg ok'; msg.textContent = L('wOk'); welcomeKey = ''; setTimeout(finish, 1300); }
    else { msg.className = 'msg bad'; msg.textContent = L('wBad') + (r.error || '') + L('wSavedAnyway'); }
  };
  keyIn.onkeydown = e => { if (e.key === 'Enter') go.click(); };
  const paste = el('button', {type: 'button', class: 'ghost', text: '📋 ' + L('wPaste'), onclick: async () => {
    try { keyIn.value = welcomeKey = (await navigator.clipboard.readText()).trim(); keyIn.focus(); } catch (e) { keyIn.focus(); } }});
  const lang = el('div', {class: 'wlang'}, ...[['bn', 'বাংলা'], ['en', 'English']].map(([code, label]) =>
    el('button', {type: 'button', class: UI === code ? 'on' : '', text: label, onclick: () => { UI = code; store('uilang', UI); applyLanguage(); }})));
  card.append(lang, el('img', {class: 'orb', src: '/logo.svg', alt: ''}), el('h2', {id: 'wTitle', text: L('wTitle')}),
    el('p', {class: 'lead', text: L('wLead')}), ol,
    el('button', {type: 'button', class: 'get', text: L('wGet'), onclick: async () => {
      const r = await post('/open_link', {url: AI_STUDIO}).catch(() => ({}));
      if (!r.ok) window.open(AI_STUDIO, '_blank', 'noopener');
      msg.className = 'msg'; msg.textContent = L('wOpened'); keyIn.focus(); }}),
    el('div', {class: 'keyrow'}, keyIn, paste), go, msg,
    el('button', {type: 'button', class: 'later', text: L('wLater'), onclick: finish}),
    el('p', {class: 'private', text: L('wPrivate')}));
}
const NEWS = {shown: false};
async function maybeNews() {
  try {
    const r = await getJSON('/whatsnew');
    if (!r.news) return;
    NEWS.shown = true;
    const card = $('wCard'); card.replaceChildren();
    const ul = el('ul', {style: 'text-align:left; margin:0 0 16px; padding-left:20px; line-height:1.6'});
    r.news.items.forEach(t => ul.append(el('li', {text: t})));
    const done = async () => { await post('/whatsnew/seen', {}); NEWS.shown = false; $('welcome').classList.remove('open'); $('t').focus(); };
    card.append(el('img', {class: 'orb', src: '/logo.svg', alt: ''}), el('h2', {id: 'wTitle', text: L('newsTitle')(r.news.version)}), ul,
      el('button', {type: 'button', class: 'primary go', text: L('newsOk'), onclick: done}));
    $('welcome').classList.add('open');
  } catch (e) {}
}
async function maybeWelcome() {
  try {
    const s = await getJSON('/settings');
    setWake(!!s.wake_word);
    if (!s.has_key && !s.onboarded) { renderWelcome(); $('welcome').classList.add('open'); setTimeout(() => $('wKey') && $('wKey').focus(), 50); }
    else maybeNews();
  } catch (e) {}
}
document.querySelectorAll('.switch button').forEach(b => b.onclick = () => { UI = b.dataset.ui; store('uilang', UI); applyLanguage(); });
$('helpBtn').onclick = () => { $('help').classList.add('open'); $('helpClose').focus(); };
$('helpClose').onclick = () => $('help').classList.remove('open');
$('help').onclick = e => { if (e.target.id === 'help') $('help').classList.remove('open'); };
document.addEventListener('keydown', e => { if (e.key === 'Escape') $('help').classList.remove('open'); });

function busy(delta) { pending += delta; document.body.classList.toggle('busy', pending > 0); }
function toBottom() { scroller.scrollTop = scroller.scrollHeight; }
function add(text, cls) {
  document.body.classList.add('chatting');
  const d = document.createElement('div'); d.className = 'msg ' + cls; d.textContent = text;
  log.appendChild(d); toBottom(); return d;
}
function addWaiting() {
  const d = add('', 'bot wait');
  d.innerHTML = '<span class="dots"><span></span><span></span><span></span></span><span class="label"></span>';
  return d;
}
async function post(url, body) {
  body.lang = UI; if (currentChat) body.chat_id = currentChat;
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  return r.json();
}

// ---------- Teaching ----------
function teachBox(bubble, text) {
  if (bubble.querySelector('.teach')) return;
  const box = document.createElement('div'); box.className = 'teach';
  const sel = document.createElement('select');
  const opts = [['', L('whatIsIt')]].concat(Object.entries(INTENTS)).concat([['__new', L('newKind')]]);
  opts.forEach(([k, v]) => { const o = document.createElement('option'); o.value = k; o.textContent = v; sel.appendChild(o); });
  const btn = document.createElement('button'); btn.type = 'button'; btn.className = 'primary'; btn.textContent = L('teach');

  const extra = document.createElement('div'); extra.className = 'newskill'; extra.hidden = true;
  const nameIn = document.createElement('input'); nameIn.placeholder = L('skillName');
  const typeSel = document.createElement('select');
  Object.entries(TYPES).forEach(([k, v]) => { const o = document.createElement('option'); o.value = k; o.textContent = v; typeSel.appendChild(o); });
  const valIn = document.createElement('input');
  const setHint = () => valIn.placeholder = L('hint_' + typeSel.value) || '';
  typeSel.onchange = setHint; setHint();
  const exIn = document.createElement('textarea'); exIn.rows = 3; exIn.placeholder = L('examplesBox');
  extra.append(nameIn, typeSel, valIn, exIn);

  sel.onchange = () => { extra.hidden = sel.value !== '__new'; if (!extra.hidden) nameIn.focus(); };
  btn.onclick = async () => {
    if (!sel.value) { sel.focus(); return; }
    if (sel.value === '__new') {
      if (!nameIn.value.trim() || !valIn.value.trim()) { (nameIn.value.trim() ? valIn : nameIn).focus(); return; }
      box.remove(); busy(1);
      try { show(await post('/new_skill', {text, name: nameIn.value, type: typeSel.value, value: valIn.value, examples: exIn.value})); }
      finally { busy(-1); }
      loadIntents(); return;
    }
    box.remove(); busy(1);
    try { show(await post('/teach', {text, intent: sel.value})); } finally { busy(-1); }
  };
  box.append(sel, btn, extra); bubble.appendChild(box); toBottom();
}

// ---------- Showing replies ----------
function chipButton(label, title, onclick) {
  const b = document.createElement('button'); b.type = 'button'; b.className = 'chipbtn';
  b.textContent = label; b.title = title; b.onclick = onclick; return b;
}
async function speak(text, btn) {
  if (btn) { btn.disabled = true; btn.textContent = '…'; }
  try {
    const data = await post('/speak', {text});
    if (data.audio) { await new Audio(data.audio).play(); }
    else add(data.error, 'bot notice');
  } catch (e) { add(L('cantPlay') + e.message, 'bot notice'); }
  if (btn) { btn.disabled = false; btn.textContent = '🔊'; }
}
function show(data, opts) {
  opts = opts || {};
  (data.steps || []).forEach(s => {
    const b = add(s.reply, 'bot' + (s.gemini ? ' gemini' : ''));
    if (s.image) {
      const img = document.createElement('img'); img.src = s.image; img.className = 'pic'; img.alt = s.text || '';
      img.onload = toBottom; b.appendChild(img);
    }
    if (s.unknown) { teachBox(b, s.text); return; }
    const meta = document.createElement('div'); meta.className = 'meta';
    if (s.intent) {
      const label = document.createElement('span');
      label.textContent = `${L('understood')}: ${s.label} (${s.confidence})`;
      const ok = chipButton(L('right'), L('remember'), async () => {
        await post('/learn', {text: s.text, intent: s.intent});
        ok.remove(); no.remove(); label.textContent = '✓ ' + L('remembered');
      });
      const no = chipButton(L('wrongBtn'), L('wrong'), () => teachBox(b, s.text));
      meta.append(label, ok, no);
    }
    if (s.memory) { const m = document.createElement('span'); m.textContent = s.memory; meta.append(m); }
    if (s.reply && !s.reply.startsWith('⚠️')) {
      const sp = chipButton('🔊', L('listen'), () => speak(s.reply, sp)); sp.setAttribute('aria-label', L('listen'));
      meta.append(sp);
    }
    if (meta.childNodes.length) b.appendChild(meta);
    if (opts.speak && PREFS.autoSpeak && (s.gemini || s.memory) && !s.image) speak(s.reply);   // A spoken question gets a spoken answer
  });
  if (data.confirm) {
    if (confirm(data.confirm.question)) send(data.confirm.text, true);
    else add(L('cancelled'), 'bot notice');
  }
}
async function send(text, confirmed, opts) {
  const waiting = addWaiting(); busy(1);
  try { await ensureChat(); } catch (e) {}
  const slow = setTimeout(() => waiting.querySelector('.label').textContent = L('asking'), 1800);
  try { const data = await post('/command', {text, confirmed}); waiting.remove(); show(data, opts); loadChips(); loadStatus(); loadChats(); loadNotifs(); }
  catch (e) { waiting.className = 'msg bot notice'; waiting.textContent = L('noConn'); }
  finally { clearTimeout(slow); busy(-1); }
}
$('f').onsubmit = e => {
  e.preventDefault();
  const text = input.value.trim(); if (!text) return;
  add(text, 'me'); input.value = '';
  send(text, false);   // The next command can be given without waiting (parallel)
};

// ---------- Asking with an image (📎) ----------
const picker = $('picker');
$('attach').onclick = () => picker.click();
function shrink(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error(L('badFile')));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new Error(L('badImage')));
      img.onload = () => {
        const scale = Math.min(1, 1600 / Math.max(img.width, img.height));
        const c = document.createElement('canvas');
        c.width = Math.round(img.width * scale); c.height = Math.round(img.height * scale);
        c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
        resolve(c.toDataURL('image/jpeg', 0.85));
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}
picker.onchange = async () => {
  const file = picker.files[0]; picker.value = '';
  if (!file) return;
  let dataUrl;
  try { dataUrl = await shrink(file); } catch (e) { add(e.message, 'bot notice'); return; }
  const question = input.value.trim(); input.value = '';
  const mine = add(question || L('whatInPic'), 'me');
  const img = document.createElement('img'); img.src = dataUrl; img.className = 'pic'; img.alt = ''; mine.appendChild(img);
  const waiting = addWaiting(); waiting.querySelector('.label').textContent = L('looking'); busy(1);
  try { await ensureChat(); } catch (e) {}
  try { const data = await post('/look', {text: question, image: dataUrl}); waiting.remove(); show(data); loadStatus(); loadChats(); }
  catch (e) { waiting.className = 'msg bot notice'; waiting.textContent = L('noConn'); }
  finally { busy(-1); }
};

// ---------- Voice commands ----------
const Speech = window.SpeechRecognition || window.webkitSpeechRecognition;
const micBtn = $('mic'), langBtn = $('lang');
let voiceLang = store('lang') || 'bn-BD';
function showVoiceLang() { langBtn.textContent = voiceLang === 'bn-BD' ? L('voiceBn') : L('voiceEn'); }
langBtn.onclick = () => { voiceLang = voiceLang === 'bn-BD' ? 'en-US' : 'bn-BD'; store('lang', voiceLang); showVoiceLang(); };
if (!Speech) {
  micBtn.onclick = () => add(L('noVoice'), 'bot notice');
} else {
  const rec = new Speech();
  rec.interimResults = true;
  let listening = false, finalText = '';
  const setListening = on => { listening = on; micBtn.classList.toggle('on', on); document.body.classList.toggle('listening', on); };
  rec.onresult = e => {
    let interim = ''; finalText = '';
    for (const r of e.results) (r.isFinal ? (finalText += r[0].transcript) : (interim += r[0].transcript));
    input.value = finalText || interim;
  };
  rec.onend = () => {
    setListening(false);
    const text = (finalText || input.value).trim();
    if (text) { add('🎤 ' + text, 'me'); input.value = ''; send(text, false, {speak: true}); }
  };
  rec.onerror = e => {
    if (e.error === 'not-allowed') add(L('micDenied'), 'bot notice');
    else if (e.error === 'network') add(L('voiceNet'), 'bot notice');
    else if (e.error !== 'no-speech' && e.error !== 'aborted') add(L('voiceErr') + e.error, 'bot notice');
  };
  micBtn.onclick = () => {
    if (listening) { rec.stop(); return; }
    finalText = ''; input.value = ''; rec.lang = voiceLang;
    try { rec.start(); setListening(true); } catch (e) {}
  };
  window.zoeListen = () => { if (!listening) { chime(); setTimeout(() => micBtn.click(), 250); } };
  document.addEventListener('keydown', e => { if (e.ctrlKey && e.code === 'Space') { e.preventDefault(); micBtn.click(); } });
}


// ---------- Hub owner's page ----------
async function renderHubOwner(body, d) {
  const box = el('div');
  body.append(el('p', {class: 'sub', text: L('ownerTitle')}), box);
  if (!d.hub_owner) {
    if (d.hub_has_owner) { box.append(el('p', {class: 'muted', text: L('ownerOther')})); return; }
    const msg = el('span', {class: 'saved'});
    box.append(el('p', {class: 'muted', text: L('ownerClaimSub')}),
      el('button', {type: 'button', class: 'primary', text: L('ownerClaim'), onclick: async () => {
        if (!confirm(L('ownerClaimConfirm'))) return;
        msg.textContent = '…';
        const r = await post('/hub/claim', {});
        if (r.ok) renderTab(); else msg.textContent = '⚠️ ' + (r.error === 'already claimed' ? L('ownerOther') : r.error); }}), msg);
    return;
  }
  const list = await post('/hub/admin/list', {});
  if (!list.ok) { box.append(el('p', {class: 'muted', text: '⚠️ ' + (list.error || '')})); return; }
  box.append(el('p', {class: 'muted', text: L('ownerSub')}),
    row(L('reviewLbl'), L('reviewSub'), toggle(list.review, async v => { await post('/hub/admin/review', {on: v}); renderTab(); }, L('reviewLbl'))));
  const kindName = {examples: L('kExamples'), skills: L('kSkills'), routines: L('kRoutines'), memory: L('kMemory')};
  const countText = c => ['examples', 'skills', 'routines', 'memory'].filter(k => c[k]).map(k => `${kindName[k]} ${c[k]}`).join(' · ') || L('nothingShared');
  list.people.forEach(p => {
    const detail = el('div', {style: 'margin:0 0 10px 14px'});
    const who = (p.name || L('noName')) + (p.owner ? ' ' + L('youOwner') : '') + (p.blocked ? ' 🚫' : '');
    const buttons = [];
    if (p.pending) {
      buttons.push(el('button', {type: 'button', class: 'primary', text: L('approve'), onclick: async () => { await post('/hub/admin/approve', {cid: p.cid}); renderTab(); }}),
                   el('button', {type: 'button', class: 'ghost', text: L('reject'), onclick: async () => { await post('/hub/admin/reject', {cid: p.cid}); renderTab(); }}));
    }
    buttons.push(el('button', {type: 'button', class: 'ghost', text: L('view'), onclick: async () => {
      if (detail.childNodes.length) { detail.replaceChildren(); return; }
      detail.append(el('span', {class: 'muted', text: '…'}));
      const r = await post('/hub/admin/person', {cid: p.cid});
      detail.replaceChildren();
      const section = (items, title, removable) => {
        detail.append(el('div', {class: 'when', text: title}));
        let any = false;
        ['examples', 'skills', 'routines', 'memory'].forEach(kind => (items[kind] || []).forEach(it => {
          any = true;
          const line = el('div', {class: 'item-row'}, el('div', {class: 'body'}, el('b', {text: it.text}),
            el('span', {text: `${kindName[kind]}${it.extra ? ' · ' + (typeof it.extra === 'string' ? it.extra : JSON.stringify(it.extra)) : ''}`})));
          if (removable) line.append(el('button', {type: 'button', class: 'ghost danger', text: L('remove'), onclick: async () => {
            await post('/hub/admin/remove', {cid: p.cid, kind, key: it.key}); line.remove(); }}));
          detail.append(line);
        }));
        if (!any) detail.append(el('p', {class: 'muted', text: L('nothingShared')}));
      };
      if (r.ok) { section(r.items, L('liveItems'), true); if (r.pending) section(r.pending, L('pendingItems'), false); }
      else detail.append(el('p', {class: 'muted', text: '⚠️ ' + (r.error || '')}));
    }}));
    if (!p.owner) buttons.push(el('button', {type: 'button', class: p.blocked ? 'ghost' : 'ghost danger', text: p.blocked ? L('unblock') : L('block'), onclick: async () => {
      if (!p.blocked && !confirm(L('blockConfirm'))) return;
      await post('/hub/admin/block', {cid: p.cid, blocked: !p.blocked}); renderTab(); }}));
    box.append(el('div', {class: 'item-row'},
      el('div', {class: 'body'}, el('b', {text: who}), el('span', {text: countText(p.counts)}),
        el('div', {class: 'when', text: [p.updated ? since(new Date(p.updated).toISOString()) : '', p.version ? 'v' + p.version : '',
          p.pending ? L('pendingNote')(countText(p.pending)) : ''].filter(Boolean).join(' · ')})),
      el('div', {style: 'display:flex; gap:6px; flex-wrap:wrap; justify-content:flex-end'}, ...buttons)), detail);
  });
}

// ---------- "Hey Zoe": turn the mic on when the name is heard ----------
function chime() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    [[660, 0], [990, 0.12]].forEach(([hz, at]) => {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.frequency.value = hz; o.connect(g); g.connect(ctx.destination);
      g.gain.setValueAtTime(0.0001, ctx.currentTime + at);
      g.gain.exponentialRampToValueAtTime(0.18, ctx.currentTime + at + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + at + 0.22);
      o.start(ctx.currentTime + at); o.stop(ctx.currentTime + at + 0.25);
    });
  } catch (e) {}
}
const WAKE = {on: false, seen: null, timer: null};
async function pollWake() {
  try {
    const w = await getJSON('/wake');
    if (WAKE.seen === null) WAKE.seen = w.count;
    else if (w.count > WAKE.seen) { WAKE.seen = w.count; if (window.zoeListen) window.zoeListen(); }
  } catch (e) {}
}
function setWake(on) {
  WAKE.on = on; clearInterval(WAKE.timer);
  if (on) { pollWake(); WAKE.timer = setInterval(pollWake, 1000); }
}
if (new URLSearchParams(location.search).get('listen')) {
  history.replaceState(null, '', '/');
  setTimeout(() => window.zoeListen && window.zoeListen(), 900);
}

// ---------- Status, suggestions, task list ----------
async function loadStatus() {
  try {
    const s = await (await fetch('/status?lang=' + UI)).json();
    const el = $('status');
    el.className = s.state === 'online' ? 'online' : (s.state === 'offline' ? 'offline' : '');
    $('statusText').textContent = {online: L('stOnline'), offline: L('stOffline'), nokey: L('stNokey')}[s.state] || L('stUnknown');
    el.title = [s.detail, s.model ? `${L('stModel')}: ${s.model}` : '', s.time || '',
                `${L('stMemory')}: ${s.memory}`].filter(Boolean).join('\n');
  } catch (e) {}
}
async function loadChips() {
  try {
    const data = await (await fetch('/suggest?lang=' + UI)).json();
    const chips = $('chips'); chips.innerHTML = '';
    $('chipsTitle').hidden = !data.length;
    data.forEach(t => {
      const c = document.createElement('button'); c.type = 'button'; c.className = 'chip'; c.textContent = t;
      c.onclick = () => { add(t, 'me'); send(t, false); };
      chips.appendChild(c);
    });
  } catch (e) {}
}
function loadIntents() {
  fetch('/intents?lang=' + UI).then(r => r.json()).then(d => { INTENTS = d.intents; TYPES = d.types; });
}

// ---------- Separate chats ----------
let creating = null;
async function ensureChat() {
  if (currentChat) return currentChat;
  if (!creating) creating = post('/chats/new', {}).then(c => { currentChat = c.id; store('chat', c.id); creating = null; return c.id; });
  return creating;
}
function startNewChat() {
  currentChat = null; store('chat', '');
  log.innerHTML = ''; document.body.classList.remove('chatting', 'side-open');
  renderChatList(); input.focus();
}
function bubbleMeta(b, m) {
  const meta = document.createElement('div'); meta.className = 'meta';
  if (m.label) { const l = document.createElement('span'); l.textContent = `${L('understood')}: ${m.label}${m.confidence ? ' (' + m.confidence + ')' : ''}`; meta.append(l); }
  if (m.memory) { const s = document.createElement('span'); s.textContent = m.memory; meta.append(s); }
  if (m.text && !m.text.startsWith('⚠️')) { const sp = chipButton('🔊', L('listen'), () => speak(m.text, sp)); sp.setAttribute('aria-label', L('listen')); meta.append(sp); }
  if (meta.childNodes.length) b.appendChild(meta);
}
function renderStored(chat) {
  log.innerHTML = '';
  (chat.messages || []).forEach(m => {
    const b = add(m.text, m.role === 'user' ? 'me' : 'bot' + (m.gemini ? ' gemini' : ''));
    if (m.image) { const img = document.createElement('img'); img.src = m.image; img.className = 'pic'; img.alt = ''; img.onload = toBottom; b.appendChild(img); }
    if (m.role !== 'user') bubbleMeta(b, m);
  });
  if (!(chat.messages || []).length) document.body.classList.remove('chatting');
  toBottom();
}
async function openChat(id) {
  const chat = await (await fetch('/chat?id=' + encodeURIComponent(id), {cache: 'no-store'})).json();
  document.body.classList.remove('side-open');
  if (chat.error) { startNewChat(); return; }
  currentChat = id; store('chat', id); renderStored(chat); renderChatList();
}
function groupOf(iso) {
  const d = new Date(iso), now = new Date();
  const day = x => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const diff = Math.round((day(now) - day(d)) / 86400000);
  return diff <= 0 ? 'today' : diff === 1 ? 'yesterday' : 'earlier';
}
function renderChatList() {
  const list = $('chatList'); if (!list) return;
  chatsShown = JSON.stringify([CHATS, currentChat, UI]);
  list.innerHTML = '';
  if (!CHATS.length) { const li = document.createElement('li'); li.className = 'empty-list'; li.textContent = L('noChats'); list.appendChild(li); return; }
  let lastGroup = null;
  CHATS.forEach(c => {
    const g = groupOf(c.updated);
    if (g !== lastGroup) { const h = document.createElement('li'); h.className = 'group'; h.textContent = L(g); list.appendChild(h); lastGroup = g; }
    const li = document.createElement('li'); li.className = 'item' + (c.id === currentChat ? ' active' : '');
    const open = document.createElement('button'); open.type = 'button'; open.className = 'open'; open.textContent = c.title; open.title = c.title;
    open.onclick = () => openChat(c.id);
    const ren = document.createElement('button'); ren.type = 'button'; ren.className = 'act'; ren.textContent = '✎';
    ren.title = L('rename'); ren.setAttribute('aria-label', L('rename'));
    ren.onclick = () => {
      const field = document.createElement('input'); field.value = c.title; li.replaceChildren(field); field.focus(); field.select();
      let done = false;
      const finish = async save => {
        if (done) return; done = true;
        if (save && field.value.trim() && field.value.trim() !== c.title) await post('/chats/rename', {id: c.id, title: field.value.trim()});
        loadChats();
      };
      field.onkeydown = e => { if (e.key === 'Enter') finish(true); if (e.key === 'Escape') finish(false); };
      field.onblur = () => finish(true);
    };
    const del = document.createElement('button'); del.type = 'button'; del.className = 'act'; del.textContent = '🗑';
    del.title = L('del'); del.setAttribute('aria-label', L('del'));
    del.onclick = async () => {
      if (!confirm(L('confirmDelete'))) return;
      await post('/chats/delete', {id: c.id});
      if (c.id === currentChat) startNewChat();
      loadChats();
    };
    li.append(open, ren, del); list.appendChild(li);
  });
}
let chatsShown = '';
async function loadChats() {
  if ($('chatSearch') && $('chatSearch').value.trim()) return;      // Don't change the list while search results are shown
  let fresh;
  try { fresh = await (await fetch('/chats', {cache: 'no-store'})).json(); } catch (e) { return; }
  CHATS = fresh;
  const key = JSON.stringify([CHATS, currentChat, UI]);
  if (key !== chatsShown) renderChatList();   // Don't redraw the list if nothing changed, so clicks aren't lost
}
$('newChat').onclick = startNewChat;
let searchTimer = null;
$('chatSearch').oninput = () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(async () => {
    const q = $('chatSearch').value.trim();
    if (!q) { chatsShown = ''; loadChats(); return; }
    const found = await getJSON('/chats/search?q=' + encodeURIComponent(q));
    const list = $('chatList'); list.innerHTML = '';
    if (!found.length) { const li = document.createElement('li'); li.className = 'empty-list'; li.textContent = L('noFound'); list.appendChild(li); return; }
    found.forEach(c => {
      const li = document.createElement('li'); li.className = 'item' + (c.id === currentChat ? ' active' : '');
      const open = document.createElement('button'); open.type = 'button'; open.className = 'open';
      open.append(c.title, el('span', {class: 'snippet', text: c.snippet}));
      open.onclick = () => openChat(c.id);
      li.appendChild(open); list.appendChild(li);
    });
  }, 250);
};
$('chatSearch').onkeydown = e => { if (e.key === 'Escape') { $('chatSearch').value = ''; $('chatSearch').oninput(); } };
$('menuBtn').onclick = () => document.body.classList.toggle('side-open');
$('scrim').onclick = () => document.body.classList.remove('side-open');
document.addEventListener('keydown', e => {
  if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === 'o') { e.preventDefault(); startNewChat(); }   // Ctrl+Shift+O: new chat
});


// ---------- Text for the newer sections (both languages) ----------
Object.assign(TEXT.bn, {
  settings: 'সেটিংস', about: 'পরিচিতি', notifications: 'নোটিফিকেশন', close: 'বন্ধ করুন',
  tabGeneral: 'সাধারণ', tabZoe: `${NAME} ও Gemini`, tabNotif: 'নোটিফিকেশন', tabManage: 'দক্ষতা ও রুটিন',
  tabNotes: 'নোট', tabData: 'ডেটা ও গোপনীয়তা', tabAbout: 'পরিচিতি', tabPhone: '📱 ফোন',
  leadPhone: 'ফোন থেকে বললেই পিসির Zoe করে দেবে — বাসায় বা বাইরে, যেকোনো জায়গা থেকে। ফোনে কল আর WhatsApp মেসেজও করাতে পারবেন: "das ke call dao"।',
  phoneNoHub: 'ফোন চালাতে অনলাইন হাব লাগে (সেটিংস → শেয়ার্ড শেখা)। হাব যুক্ত করলে এখানে লিংক আসবে।',
  phoneStart: 'ফোন যুক্ত করুন', phoneLinkLbl: 'এই লিংকটা ফোনে খুলুন',
  phoneLinkSub: 'ফোনের Chrome-এ খুলে ⋮ → "Add to Home screen" চাপুন, তাহলে অ্যাপের মতো আইকন পাবেন। লিংকটা গোপন চাবি — অন্য কাউকে দেবেন না।',
  phoneCopy: 'লিংক কপি', phoneWa: 'WhatsApp-এ নিজেকে পাঠান', phoneMail: 'ইমেইলে পাঠান',
  phoneReset: 'নতুন লিংক বানান', phoneResetSub: 'ফোন হারালে বা লিংক অন্য কেউ পেলে: আগের লিংক আর কাজ করবে না।',
  phoneConfirmReset: 'আগের লিংকের ফোন আর Zoe চালাতে পারবে না। নতুন লিংক বানাবো?',
  phoneOk: '✅ হাবের সাথে যুক্ত — ফোন থেকে বললেই এখানে কাজ হবে।', phoneWait: '⏳ হাবের সাথে যুক্ত হচ্ছে…',
  phoneHubOld: 'হাব পুরনো সংস্করণের হতে পারে। নতুন zoe_hub.gs বসিয়ে Deploy → Manage deployments → New version করুন।',
  phoneCallHow: 'কল করাতে নম্বর শিখিয়ে দিন: "mone rekho das er phone 01XXXXXXXXX"',
  leadGeneral: 'অ্যাপ দেখতে আর চালাতে যেমন ভালো লাগে।', leadZoe: `${NAME}-র নাম, কণ্ঠ আর Gemini সংযোগ।`,
  leadNotif: 'রিমাইন্ডার আর খবর কীভাবে জানাবো।', leadManage: 'আপনার শেখানো কাজ আর রুটিন।',
  leadNotes: '"note rakho ..." বলে যা লিখে রেখেছেন।', leadData: 'সব ডেটা আপনার নিজের ফোল্ডারে থাকে, এই পিসিতে বা আপনার বাছাই করা ড্রাইভে। এখান থেকে সরান, দেখুন বা মুছুন।',
  uiLang: 'অ্যাপের ভাষা', theme: 'থিম', themeDark: 'গোধূলি', themeLight: 'ভোর', textSize: 'লেখার আকার',
  sizeS: 'ছোট', sizeM: 'মাঝারি', sizeL: 'বড়', enterSend: 'Enter চাপলেই পাঠাবে', enterSendSub: 'বন্ধ থাকলে Ctrl+Enter দিয়ে পাঠাবেন; Shift+Enter নতুন লাইন',
  autoSpeak: 'মুখে প্রশ্ন করলে উত্তরও মুখে বলবে', autoSpeakSub: '🎤 দিয়ে বললে Gemini-র উত্তর শোনাবে',
  nameLbl: 'নাম', nameSub: 'নাম বদলালে পরের বার থেকে নতুন নামে পরিচয় দেবে', save: 'সেভ করুন', saved: 'সেভ হয়েছে ✓',
  geminiOn: 'Gemini ব্যবহার করবে', geminiOnSub: 'বন্ধ থাকলে ইন্টারনেট থাকলেও শুধু নিজের মডেল আর স্মৃতি দিয়ে চলবে',
  keyLbl: 'Gemini API key', keySub: 'Google AI Studio → API keys থেকে পাওয়া key এখানে বসান', keySaved: 'সেভ করা key: ', noKey: 'কোনো key নেই',
  keyPh: 'AQ... বা AIza...', test: 'সংযোগ পরীক্ষা', testing: 'পরীক্ষা হচ্ছে...', testOk: 'সংযুক্ত ✓ ', testFail: 'হয়নি: ',
  voiceLbl: 'কণ্ঠ', voiceSub: '🔊 চাপলে উত্তর যে কণ্ঠে পড়বে', preview: 'শুনে দেখুন', previewText: `হ্যালো, আমি ${NAME}। এই কণ্ঠে কথা বলবো।`,
  learnLbl: 'নিজে নিজে শেখা', learnSub: 'নিশ্চিতভাবে বোঝা কমান্ড মনে রেখে আরও ভালো হবে',
  popupLbl: 'রিমাইন্ডারে Windows পপআপ', soundLbl: 'রিমাইন্ডারে শব্দ', dndLbl: 'বিরক্ত করবেন না',
  dndSub: 'চালু থাকলে পপআপ আর শব্দ বন্ধ, খবর শুধু 🔔-তে জমা থাকবে', toastLbl: 'অ্যাপের ভেতরে ছোট বার্তা', toastSub: 'নতুন খবর এলে কোণে কয়েক সেকেন্ড দেখাবে',
  wakeLbl: `"Hey ${NAME}" বললে শুনবে`, wakeSub: `${NAME} চালু থাকলে (উইন্ডো বন্ধ থাকলেও) "Hey ${NAME}", "Hi ${NAME}" বা "OK ${NAME}" শুনলে টুং শব্দ করে আপনার কমান্ড শুনবে। নাম চেনাটা পুরো অফলাইনে এই পিসিতেই হয়; তার আগে কিছু রেকর্ড হয় না বা কোথাও যায় না।`,
  wakeOn: `✅ শুনছি। "Hey ${NAME}" বলে দেখুন।`, wakeStarting: 'চালু হচ্ছে…',
  ownerTitle: 'হাব পরিচালনা (মালিক)', ownerClaim: 'আমি এই হাবের মালিক: নিয়ন্ত্রণ নিন',
  ownerClaimSub: 'যিনি হাবটা বানিয়েছেন, তিনি একবার এটা চাপলে এই পিসি থেকে দেখতে পারবেন কে কী শেয়ার করছে, ভুল শেখা মুছতে আর কাউকে ব্লক করতে পারবেন। একবার নেওয়া হলে আর কেউ নিতে পারবে না।',
  ownerClaimConfirm: 'এই পিসিকে হাবের মালিক বানাবো? (শুধু যিনি হাবটা বানিয়েছেন তিনিই এটা করবেন)',
  ownerOther: 'এই হাবের মালিক আগে থেকেই আছেন।', ownerSub: 'মুছে দিলে বা ব্লক করলে এক মিনিটের মধ্যে সবার Zoe থেকে সরে যায়। কারো নিজের পিসিতে তার শেখা থেকেই যায়, শুধু অন্যদের কাছে যায় না।',
  reviewLbl: 'নতুন শেখা আমার অনুমোদনের পর সবার কাছে যাবে', reviewSub: 'চালু থাকলে কেউ নতুন কিছু শেয়ার করলে আগে এখানে "অপেক্ষায়" দেখাবে; আপনি "অনুমোদন" দিলে তবেই সবাই পাবে।',
  kExamples: 'কমান্ড', kSkills: 'দক্ষতা', kRoutines: 'রুটিন', kMemory: 'স্মৃতি', nothingShared: 'কিছু শেয়ার করেনি', noName: 'নাম নেই',
  youOwner: '(আপনি)', view: 'দেখুন', remove: 'মুছুন', block: 'ব্লক', unblock: 'আনব্লক', approve: 'অনুমোদন', reject: 'বাতিল',
  blockConfirm: 'ব্লক করবো? তার শেয়ার করা সব শেখা সবার Zoe থেকে সরে যাবে, আর নতুন কিছু শেয়ার করতে পারবে না।',
  liveItems: 'এখন সবাই যা পাচ্ছে', pendingItems: 'অনুমোদনের অপেক্ষায়', pendingNote: t => `⏳ অপেক্ষায়: ${t}`,
  searchChats: 'চ্যাট খুঁজুন', noFound: 'কিছু পাওয়া যায়নি',
  newsTitle: v => `${NAME} ${v}-এ নতুন যা এসেছে`, newsOk: 'দারুণ, চলো শুরু করি',
  checkTitle: 'সব ঠিক আছে কি না দেখুন', checkSub: 'ইন্টারনেট, Gemini, হাব, ডেটা ফোল্ডার, মাইক সব একবারে পরীক্ষা করে জানাবে কোথায় সমস্যা।',
  checkBtn: 'পরীক্ষা করুন', checking: 'পরীক্ষা হচ্ছে… (কয়েক সেকেন্ড)', chkVoice: 'মুখে বলা কমান্ড', chkVoiceOk: 'এই উইন্ডো কথা বুঝতে পারে (ইন্টারনেট লাগে)',
  chkMic: 'মাইকের অনুমতি', mic_granted: 'দেওয়া আছে', mic_prompt: 'প্রথমবার 🎤 চাপলে চাইবে', mic_denied: 'বন্ধ করা আছে',
  micFix: 'ঠিকানার ঘরের পাশের 🔒/🎤 চিহ্নে ক্লিক করে মাইক Allow করুন, তারপর Zoe আবার খুলুন।',
  browserLbl: 'ওয়েবসাইট কোন ব্রাউজারে খুলবে', browserSub: 'কমান্ডে "chrome e" বা "in edge" বললে সেটাতেই খুলবে; না বললে এখানে যেটা বাছবেন।', browserDefault: 'Windows-এর ডিফল্ট',
  profileLbl: 'কোন প্রোফাইলে (Gmail)', profileSub: 'কয়েকটা Gmail দিয়ে সাইন-ইন থাকলে কোনটায় খুলবে। কমান্ডে ইমেইল বললে সেটাতে খোলে।', profileLast: 'শেষ যেটা ব্যবহার করেছেন',
  colabSub: 'বলুন: "colab e train notebook gpu diye run koro tarpor eval notebook"। একই অ্যাকাউন্টে একটার পর একটা চলে, আলাদা অ্যাকাউন্টে (কমান্ডে ইমেইল বললে) একসাথে। প্রতিটা অ্যাকাউন্টের জন্য Zoe-র আলাদা ব্রাউজার জানালা আছে; সেখানে একবার সাইন-ইন করতে হয়।',
  mainAccount: 'মূল অ্যাকাউন্ট', colabBrowser: 'Zoe-র ব্রাউজার জানালা', openSignin: 'খুলুন / সাইন-ইন', colabAccPh: 'নতুন অ্যাকাউন্টের ইমেইল (ঐচ্ছিক)', stop: 'থামান',
  st_queued: 'অপেক্ষায়', st_running: 'চলছে', st_done: 'শেষ', st_failed: 'হয়নি', st_cancelled: 'থামানো', st_opened: 'খোলা হয়েছে',
  contactsTitle: 'পরিচিতজন', contactsSub: 'নাম বললেই চ্যাট খোলা বা মেসেজ পাঠানোর জন্য: "Shin er chat kholo", "Shin ke message dao: hi"। চ্যাটে "mone rekho Shin er instagram shin.k" বললেও যোগ হয়। শুধু এই পিসিতে থাকে, কখনো শেয়ার হয় না।',
  cName: 'নাম (যেমন Shin)', cPlatform: 'কোথায়', cValue: 'username বা WhatsApp নম্বর',
  factsTitle: 'আপনার সম্পর্কে Zoe যা জানে', factsSub: 'চ্যাটে "mone rekho amar …" বললেও এখানে যোগ হয়। এগুলো শুধু আপনার; হাবে বা কারো সাথে শেয়ার হয় না।',
  factsPh: 'যেমন: আমার জন্মদিন ৫ জুন', factsAdd: 'যোগ করুন',
  schedTitle: 'সময়সূচি', noSched: 'কোনো সময়সূচি নেই। চ্যাটে বলুন, যেমন: "protidin sokal 9 tay gmail kholo" বা "প্রতি শুক্রবার রাত ১০টায় মনে করিয়ে দিও বিল দিতে"।',
  skillsTitle: 'নিজের বানানো দক্ষতা', routinesTitle: 'রুটিন', noSkills: 'এখনো কোনো দক্ষতা বানাননি। ভুল উত্তরে "ভুল" চেপে "নতুন ধরনের কাজ" বেছে বানাতে পারেন।',
  noRoutines: 'কোনো রুটিন নেই। লিখুন: shikho: kaj shuru = chrome kholo tarpor gmail kholo', del: 'মুছুন',
  confirmDelSkill: 'এই দক্ষতা আর তার শেখা উদাহরণগুলো মুছে ফেলবো?', noNotes: 'কোনো নোট নেই। লিখুন: note rakho kal bazar korte hobe',
  clearNotes: 'সব নোট মুছুন', confirmClearNotes: 'সব নোট মুছে ফেলবো?',
  exportLbl: 'চ্যাটগুলো ডাউনলোড', exportSub: 'সব চ্যাট একটা JSON ফাইলে', exportBtn: 'ডাউনলোড',
  folderLbl: 'ডেটা ফোল্ডার খুলুন', folderBtn: 'খুলুন',
  clearChats: 'সব চ্যাট মুছুন', clearChatsSub: 'চ্যাটের তালিকা আর ছবিগুলো',
  clearMemory: 'Gemini-স্মৃতি মুছুন', clearMemorySub: 'অফলাইনে উত্তর দেওয়ার জন্য জমানো কথাবার্তা',
  clearHabits: 'অভ্যাস মুছুন', clearHabitsSub: 'কোন সময়ে কী করেন তার হিসাব',
  clearNotifs: 'নোটিফিকেশন মুছুন', resetLearning: 'শেখা সব মুছে প্রথম দিনে ফিরুন',
  resetLearningSub: 'আপনার শেখানো আর নিজে শেখা সব উদাহরণ মুছে যাবে', clearBtn: 'মুছুন', resetBtn: 'ফিরে যান',
  confirmClear: 'নিশ্চিত? এটা আর ফেরত আনা যাবে না।', done: 'হয়ে গেছে ✓',
  version: 'ভার্সন', aboutText: `${NAME} আপনার নিজের কম্পিউটার অ্যাসিস্ট্যান্ট। কাজের কমান্ড বোঝে নিজের ছোট মডেলে, যেটা আপনার কাছ থেকে শিখে প্রতিদিন আরও ভালো হয়। ইন্টারনেট থাকলে কথাবার্তায় Gemini সাহায্য করে।`,
  stExamples: 'শেখা উদাহরণ', stKinds: 'ধরনের কাজ', stSkills: 'নিজের দক্ষতা', stRoutines: 'রুটিন', stChats: 'চ্যাট',
  stMemoryN: 'স্মৃতিতে কথাবার্তা', stNotes: 'নোট', dataAt: 'সব ডেটা আছে এখানে:',
  techLine: 'নিজের মডেল: scikit-learn · কথাবার্তা, ছবি আর কণ্ঠ: Google Gemini',
  tabShared: 'শেয়ার করা শেখা', leadShared: 'আপনার Zoe অন্যদের Zoe-র সাথে শেখা ভাগ করে নেয়, ব্যক্তিগত কিছু নয়। সবাই সবার ব্যবহার থেকে শেখে, তাই সবার Zoe-ই প্রতিদিন আরও ভালো হয়।',
  neverShared: '🔒 যা কখনো শেয়ার হয় না: চ্যাট, নোটের লেখা, রিমাইন্ডার আর সার্চের বিষয়, অভ্যাস, সেটিংস, Gemini key, আর নম্বর, ইমেইল, পাসওয়ার্ড বা লিংক থাকা যেকোনো কিছু।',
  notConnected: 'এখনো কোনো শেয়ার ফোল্ডারে যুক্ত নন। নিচের কোনো জায়গায় যুক্ত হলে সেখানে "Zoe Shared" ফোল্ডার তৈরি হবে (বা আগে থেকে থাকলে সেটাই ব্যবহার হবে)।',
  connectHere: 'এখানে যুক্ত হন', sharedMissing: '⚠️ শেয়ার ফোল্ডার পাওয়া যাচ্ছে না:',
  hubConnectTitle: '🌐 অনলাইন হাবে যুক্ত হন', hubConnectSub: 'হাবের Web app ঠিকানা বসান (https://script.google.com/… দিয়ে শুরু, /exec দিয়ে শেষ)। installer দিয়ে ইনস্টল করলে এটা নিজে থেকেই হয়ে যায়।',
  hubConnectBtn: 'যুক্ত হন', hubOn: '🌐 অনলাইন হাবে যুক্ত আছেন', hubOnSub: 'Google Drive বা শেয়ার ফোল্ডার লাগে না। ইন্টারনেট থাকলে প্রতি মিনিটে নিজে থেকে মিলিয়ে নেয়।',
  hubPeople: n => `হাবে মোট ${n} জন`, inviteTitle: 'অন্যদের আমন্ত্রণ জানান',
  inviteSub: 'শুধু এই লিংকটা পাঠান। তারা ডাউনলোড করে ডাবল-ক্লিক করবেন; Zoe ইনস্টল হয়ে নিজে থেকেই সবার শেখায় যুক্ত হবে আর নতুন ভার্সনও নিজে পাবে।',
  copyLink: 'লিংক কপি করুন', copied: 'কপি হয়েছে ✓', noInvite: 'হাবে এখনো installer নেই। build_zoe_windows.bat চালালে সেটা নিজে থেকেই হাবে চলে যাবে।',
  otherWay: 'অন্য পদ্ধতি: শেয়ার করা Google Drive ফোল্ডার',
  confirmLeaveHub: 'অনলাইন হাব ছেড়ে দেবো? অন্যদের শেখা আর ব্যবহার হবে না; আপনার নিজের শেখা থেকে যাবে।',
  wTitle: `স্বাগতম! আমি ${NAME}`, wLead: 'শুরু করার আগে একটা জিনিস: Gemini key। এতে আমি যেকোনো প্রশ্নের উত্তর দিতে, ছবি বুঝতে আর বানাতে পারি। বিনামূল্যে, এক মিনিটের কাজ। key ছাড়াও আমি কমান্ড বুঝি, আর যা শিখেছি তা দিয়ে অফলাইনে উত্তর দিই।',
  wSteps: ['নিচের বাটনে ক্লিক করুন, নিজের Google অ্যাকাউন্টে সাইন-ইন করুন।', '"Create API key" চাপুন, তারপর key-টা কপি করুন।', 'এখানে ফিরে এসে বসান, তারপর "শুরু করুন"।'],
  wGet: '🔑 Google AI Studio থেকে key নিন', wPaste: 'পেস্ট', wPlaceholder: 'এখানে Gemini key বসান',
  wGo: 'শুরু করুন', wChecking: 'পরীক্ষা করছি…', wOk: '✅ Gemini চালু! এখন আমাকে যেকোনো কিছু বলুন।',
  wBad: 'key-টা কাজ করছে না: ', wSavedAnyway: '। key সেভ করা আছে, সেটিংস থেকে পরে আবার পরীক্ষা করতে পারবেন।', wEmpty: 'আগে key-টা বসান।',
  wLater: 'এখন key ছাড়াই চালাবো', wPrivate: '🔒 key শুধু এই পিসিতে আপনার নিজের ফোল্ডারে থাকে, কারো সাথে শেয়ার হয় না।',
  wOpened: 'ব্রাউজারে Google AI Studio খুলেছে। key কপি করে এখানে ফিরে আসুন।',
  howTitle: 'অন্যদের কীভাবে যুক্ত করবেন',
  howSteps: ['Google Drive-এ "Zoe Shared" ফোল্ডারে রাইট-ক্লিক → Share → যাদের সাথে শেয়ার করবেন তাদের ইমেইল দিন, Editor রাখুন।',
             'তারা Google Drive-এর "Shared with me" থেকে ফোল্ডারটায় রাইট-ক্লিক → Organize → Add shortcut → My Drive।',
             'তারপর তাদের Zoe-তে: সেটিংস → শেয়ার করা শেখা → অন্য ফোল্ডার বাছুন → My Drive → Zoe Shared।'],
  connectedTo: 'যুক্ত আছেন:', syncNow: 'এখনই মিলিয়ে নিন', leave: 'ছেড়ে দিন',
  confirmLeave: 'শেয়ার ফোল্ডার ছেড়ে দেবো? অন্যদের শেখা আর ব্যবহার হবে না; আপনার নিজের শেখা থেকে যাবে।',
  myName: 'অন্যরা আপনাকে যে নামে দেখবে', myNameSub: 'ফাঁকা রাখলে শুধু একটা নম্বর দেখাবে',
  shareCmd: 'আমার কমান্ড-শেখা শেয়ার করবো', shareCmdSub: 'ব্যক্তিগত অংশ কেটে: "note rakho ..." শুধু "note rakho" হিসেবে যায়',
  shareSkills: 'আমার দক্ষতা ও রুটিন শেয়ার করবো', shareSkillsSub: 'ফোন নম্বর বা ব্যক্তিগত ফোল্ডারের ঠিকানা থাকলে সেগুলো বাদ',
  shareMemory: 'আমার Gemini কথাবার্তার স্মৃতি শেয়ার করবো', shareMemorySub: 'নম্বর, ইমেইল, পাসওয়ার্ড বা লিংক থাকা কথাবার্তা বাদ',
  useShared: 'অন্যদের শেখা ব্যবহার করবো', useSharedSub: 'বন্ধ করলে শুধু নিজের শেখা দিয়ে চলবে',
  peopleTitle: 'যারা শেখা ভাগ করছেন', noPeople: 'এখনো অন্য কেউ যুক্ত হননি।', fromOthers: 'অন্যদের কাছ থেকে পাওয়া',
  stEx: 'উদাহরণ', stSk: 'দক্ষতা', stRo: 'রুটিন', stMe: 'স্মৃতি', lastSync: 'শেষ মিলানো:', synced: 'মিলানো হয়েছে ✓',
  sharedSkillsTitle: 'অন্যদের শেয়ার করা দক্ষতা 👥', sharedRoutinesTitle: 'অন্যদের শেয়ার করা রুটিন 👥', by: n => `${n}-এর কাছ থেকে`,
  whereTitle: 'ডেটা কোথায় থাকবে', whereLead: 'শেখা, চ্যাট, নোট, সেটিংস সবকিছু এক ফোল্ডারে থাকে। Google Drive-এ রাখলে পিসিতে জায়গা লাগে না, আর অন্য পিসিতেও একই Zoe পাবেন।',
  nowAt: 'এখন আছে:', sizeIs: 'মোট আকার:', onThisPc: 'এই পিসিতে', movedTo: 'সরানো আছে',
  moveHere: 'এখানে সরান', pickOther: 'অন্য ফোল্ডার বাছুন…', backToPc: 'এই পিসিতে ফেরত আনুন', free: 'খালি',
  googleHint: 'Google Drive দেখা যাচ্ছে না? পিসিতে "Google Drive for desktop" ইনস্টল করে সাইন-ইন করুন, তারপর এই পাতা আবার খুলুন।',
  confirmMove: p => `সব ডেটা এখানে সরাবো?\n${p}\n\n${NAME} একবার নতুন করে চালু হবে।`,
  confirmExisting: p => `এই ফোল্ডারে আগে থেকেই ${NAME}-র ডেটা আছে (হয়তো অন্য পিসি থেকে):\n${p}\n\nসেটাই ব্যবহার করবো? এই পিসির এখনকার ডেটা যেখানে আছে সেখানেই থেকে যাবে।`,
  moving: 'সরানো হচ্ছে…', restarting: `সরানো হয়েছে ✓ ${NAME} নতুন করে চালু হচ্ছে…`, missingAt: '⚠️ ডেটা ফোল্ডার পাওয়া যাচ্ছে না:',
  updateAvail: v => `🎁 নতুন ভার্সন ${v} এসেছে`, updateSub: 'আপডেট করলে আপনার শেখা, চ্যাট আর সেটিংস যেমন আছে তেমনই থাকবে।',
  updateBtn: 'আপডেট করুন', updating: 'নতুন ভার্সন নামানো হচ্ছে… শেষ হলে Zoe নিজে থেকে বন্ধ হয়ে নতুনটা খুলবে।',
  autostartLbl: 'Windows চালু হলেই Zoe চালু', autostartSub: 'চুপচাপ চালু হয়ে ঘড়ির পাশে থাকবে; রিমাইন্ডার মিস হবে না',
  quitLbl: `${NAME} পুরোপুরি বন্ধ করুন`, quitSub: 'রিমাইন্ডারও বন্ধ থাকবে; আবার চালাতে ডেস্কটপের আইকনে ডাবল-ক্লিক করুন',
  quitBtn: 'বন্ধ করুন', confirmQuit: `${NAME} বন্ধ করবো?`, quitDone: `${NAME} বন্ধ হয়েছে। এই উইন্ডোটা বন্ধ করে দিন।`,
  upcoming: 'আসন্ন রিমাইন্ডার', recent: 'সাম্প্রতিক', noNotifs: 'কোনো নোটিফিকেশন নেই।', clearAll: 'সব মুছুন',
  cancelReminder: 'রিমাইন্ডার বাতিল', inMin: m => `${m} মিনিট পর`, inSec: s => `${s} সেকেন্ড পর`, inHour: h => `${h} ঘণ্টা পর`,
  ago: t => t, justNow: 'এইমাত্র', minAgo: m => `${m} মিনিট আগে`, hourAgo: h => `${h} ঘণ্টা আগে`,
});
Object.assign(TEXT.en, {
  settings: 'Settings', about: 'About', notifications: 'Notifications', close: 'Close',
  tabGeneral: 'General', tabZoe: `${NAME} & Gemini`, tabNotif: 'Notifications', tabManage: 'Skills & routines',
  tabNotes: 'Notes', tabData: 'Data & privacy', tabAbout: 'About', tabPhone: '📱 Phone',
  leadPhone: 'Tell Zoe on your phone and this PC does it — at home or anywhere. It can also make calls and WhatsApp messages on the phone: "call das".',
  phoneNoHub: 'The phone needs the online hub (Settings → Shared learning). Connect the hub and the link appears here.',
  phoneStart: 'Connect a phone', phoneLinkLbl: 'Open this link on your phone',
  phoneLinkSub: 'Open it in Chrome on the phone, then ⋮ → "Add to Home screen" for an app icon. The link is a secret key — don\'t share it.',
  phoneCopy: 'Copy link', phoneWa: 'Send to myself on WhatsApp', phoneMail: 'Send by email',
  phoneReset: 'Make a new link', phoneResetSub: 'If the phone is lost or someone else got the link: the old link stops working.',
  phoneConfirmReset: 'The phone with the old link won\'t be able to use Zoe any more. Make a new link?',
  phoneOk: '✅ Connected to the hub — anything you say on the phone runs here.', phoneWait: '⏳ Connecting to the hub…',
  phoneHubOld: 'The hub may be an old version. Paste the new zoe_hub.gs and do Deploy → Manage deployments → New version.',
  phoneCallHow: 'To make calls, teach numbers: "remember das\'s phone 01XXXXXXXXX"',
  leadGeneral: 'How the app looks and behaves.', leadZoe: `${NAME}'s name, voice and Gemini connection.`,
  leadNotif: 'How reminders and updates reach you.', leadManage: 'Tasks and routines you have taught.',
  leadNotes: 'Things you asked me to note down.', leadData: 'All data stays in your own folder, on this PC or a drive you choose. Move, review or delete it here.',
  uiLang: 'App language', theme: 'Theme', themeDark: 'Dusk', themeLight: 'Dawn', textSize: 'Text size',
  sizeS: 'Small', sizeM: 'Medium', sizeL: 'Large', enterSend: 'Send with Enter', enterSendSub: 'When off, send with Ctrl+Enter; Shift+Enter adds a new line',
  autoSpeak: 'Speak replies to voice questions', autoSpeakSub: 'When you ask with 🎤, Gemini\'s answer is read aloud',
  nameLbl: 'Name', nameSub: 'The new name is used from the next reply', save: 'Save', saved: 'Saved ✓',
  geminiOn: 'Use Gemini', geminiOnSub: 'When off, I use only my own model and memory, even online',
  keyLbl: 'Gemini API key', keySub: 'Paste the key from Google AI Studio → API keys', keySaved: 'Saved key: ', noKey: 'No key yet',
  keyPh: 'AQ... or AIza...', test: 'Test connection', testing: 'Testing...', testOk: 'Connected ✓ ', testFail: 'Failed: ',
  voiceLbl: 'Voice', voiceSub: 'The voice used when you press 🔊', preview: 'Preview', previewText: `Hi, I'm ${NAME}. This is how I sound.`,
  learnLbl: 'Learn by myself', learnSub: 'Remember commands I understood confidently',
  popupLbl: 'Windows pop-up for reminders', soundLbl: 'Sound for reminders', dndLbl: 'Do not disturb',
  dndSub: 'No pop-ups or sounds; updates wait in 🔔', toastLbl: 'In-app toasts', toastSub: 'Show new updates briefly in the corner',
  wakeLbl: `Listen for "Hey ${NAME}"`, wakeSub: `While ${NAME} is running (even with the window closed), saying "Hey ${NAME}", "Hi ${NAME}" or "OK ${NAME}" makes a chime and starts listening for your command. The name is recognised fully offline on this PC; nothing is recorded or sent before that.`,
  wakeOn: `✅ Listening. Try saying "Hey ${NAME}".`, wakeStarting: 'Starting…',
  ownerTitle: 'Hub management (owner)', ownerClaim: 'I own this hub: take control',
  ownerClaimSub: 'The person who made the hub presses this once. Then this PC can see what everyone shares, remove wrong learning and block people. Once taken, nobody else can take it.',
  ownerClaimConfirm: 'Make this PC the hub owner? (Only the person who made the hub should do this.)',
  ownerOther: 'This hub already has an owner.', ownerSub: 'Removing or blocking takes effect on everyone\'s Zoe within a minute. People keep their own learning on their own PC; it just stops reaching others.',
  reviewLbl: 'New learning reaches everyone only after I approve', reviewSub: 'When on, anything new someone shares shows here as "waiting" first; everyone gets it only after you approve.',
  kExamples: 'Commands', kSkills: 'Skills', kRoutines: 'Routines', kMemory: 'Memory', nothingShared: 'Nothing shared', noName: 'No name',
  youOwner: '(you)', view: 'View', remove: 'Remove', block: 'Block', unblock: 'Unblock', approve: 'Approve', reject: 'Reject',
  blockConfirm: 'Block this person? Everything they shared disappears from everyone\'s Zoe and they can\'t share anything new.',
  liveItems: 'What everyone gets now', pendingItems: 'Waiting for approval', pendingNote: t => `⏳ Waiting: ${t}`,
  searchChats: 'Search chats', noFound: 'Nothing found',
  newsTitle: v => `What's new in ${NAME} ${v}`, newsOk: 'Great, let\'s go',
  checkTitle: 'Check everything', checkSub: 'Tests the internet, Gemini, the hub, the data folder and the mic at once, and tells you what needs fixing.',
  checkBtn: 'Run check', checking: 'Checking… (a few seconds)', chkVoice: 'Voice commands', chkVoiceOk: 'This window can understand speech (needs internet)',
  chkMic: 'Microphone permission', mic_granted: 'Allowed', mic_prompt: 'Will be asked the first time you press 🎤', mic_denied: 'Blocked',
  micFix: 'Click the 🔒/🎤 sign next to the address and allow the microphone, then reopen Zoe.',
  browserLbl: 'Open websites in', browserSub: 'Saying "on chrome" or "in edge" in a command uses that one; otherwise the one you pick here.', browserDefault: 'Windows default',
  profileLbl: 'Which profile (Gmail)', profileSub: 'If several Gmail accounts are signed in, which one to use. Mentioning an email in a command uses that one.', profileLast: 'The last one you used',
  colabSub: 'Say: "run train notebook on colab with gpu then eval notebook". Jobs on the same account run one after another; jobs on different accounts (mention the email) run at the same time. Each account has its own Zoe browser window; sign in there once.',
  mainAccount: 'Main account', colabBrowser: "Zoe's browser window", openSignin: 'Open / sign in', colabAccPh: 'Email of another account (optional)', stop: 'Stop',
  st_queued: 'waiting', st_running: 'running', st_done: 'done', st_failed: 'failed', st_cancelled: 'stopped', st_opened: 'opened',
  contactsTitle: 'Contacts', contactsSub: 'So you can say "open Shin\'s chat" or "message Shin: hi". Saying "remember Shin\'s instagram shin.k" in chat adds one too. Kept only on this PC and never shared.',
  cName: 'Name (e.g. Shin)', cPlatform: 'Where', cValue: 'Username or WhatsApp number',
  factsTitle: 'What Zoe knows about you', factsSub: 'Saying "remember that my …" in chat adds here too. These stay yours and are never shared on the hub.',
  factsPh: 'e.g. My birthday is 5 June', factsAdd: 'Add',
  schedTitle: 'Schedules', noSched: 'No schedules yet. Say in chat, e.g. "every day at 9 am open gmail" or "every friday at 10 pm remind me to pay the bills".',
  skillsTitle: 'Your skills', routinesTitle: 'Routines', noSkills: 'No skills yet. Press "Wrong" under a reply and choose "A new kind of task".',
  noRoutines: 'No routines yet. Type: shikho: start work = open chrome then open gmail', del: 'Delete',
  confirmDelSkill: 'Delete this skill and the examples it learned?', noNotes: 'No notes yet. Say: take a note buy milk',
  clearNotes: 'Delete all notes', confirmClearNotes: 'Delete all notes?',
  exportLbl: 'Download chats', exportSub: 'All chats in one JSON file', exportBtn: 'Download',
  folderLbl: 'Open data folder', folderBtn: 'Open',
  clearChats: 'Delete all chats', clearChatsSub: 'The chat list and its images',
  clearMemory: 'Delete Gemini memory', clearMemorySub: 'Saved conversations used for offline answers',
  clearHabits: 'Delete habits', clearHabitsSub: 'What you usually do at each time',
  clearNotifs: 'Delete notifications', resetLearning: 'Reset all learning',
  resetLearningSub: 'Removes everything taught or learned since day one', clearBtn: 'Delete', resetBtn: 'Reset',
  confirmClear: 'Are you sure? This can\'t be undone.', done: 'Done ✓',
  version: 'Version', aboutText: `${NAME} is your own computer assistant. It understands commands with its own small model, which learns from you and gets better every day. When online, Gemini helps with conversation.`,
  stExamples: 'examples learned', stKinds: 'kinds of tasks', stSkills: 'your skills', stRoutines: 'routines', stChats: 'chats',
  stMemoryN: 'remembered conversations', stNotes: 'notes', dataAt: 'All data is stored in:',
  techLine: 'Own model: scikit-learn · Conversation, images and voice: Google Gemini',
  tabShared: 'Shared learning', leadShared: 'Your Zoe learns together with other people\'s Zoe, without sharing anything private. Everyone learns from everyone, so every Zoe gets better each day.',
  neverShared: '🔒 Never shared: chats, note text, what reminders and searches are about, habits, settings, Gemini key, and anything with numbers, emails, passwords or links.',
  notConnected: 'Not connected to a shared folder yet. Connecting to a place below creates a "Zoe Shared" folder there (or uses the existing one).',
  connectHere: 'Connect here', sharedMissing: '⚠️ Shared folder not found:',
  hubConnectTitle: '🌐 Connect to the online hub', hubConnectSub: 'Paste the hub\'s Web app address (starts with https://script.google.com/…, ends with /exec). Installing with the installer does this by itself.',
  hubConnectBtn: 'Connect', hubOn: '🌐 Connected to the online hub', hubOnSub: 'No Google Drive or shared folder needed. Syncs by itself every minute when online.',
  hubPeople: n => `${n} people on the hub`, inviteTitle: 'Invite others',
  inviteSub: 'Just send this link. They download it and double-click; Zoe installs, joins everyone\'s learning and gets new versions by itself.',
  copyLink: 'Copy link', copied: 'Copied ✓', noInvite: 'The hub has no installer yet. Running build_zoe_windows.bat puts it there by itself.',
  otherWay: 'Another way: a shared Google Drive folder',
  confirmLeaveHub: 'Leave the online hub? Others\' learning will no longer be used; your own learning stays.',
  wTitle: `Welcome! I'm ${NAME}`, wLead: 'One thing before we start: a Gemini key. It lets me answer any question, understand pictures and make them. It\'s free and takes a minute. Without a key I still understand commands and answer offline from what I\'ve learned.',
  wSteps: ['Click the button below and sign in to your Google account.', 'Press "Create API key", then copy the key.', 'Come back, paste it here and press "Get started".'],
  wGet: '🔑 Get a key from Google AI Studio', wPaste: 'Paste', wPlaceholder: 'Paste your Gemini key here',
  wGo: 'Get started', wChecking: 'Checking…', wOk: '✅ Gemini is on! Ask me anything.',
  wBad: 'The key isn\'t working: ', wSavedAnyway: '. The key is saved; you can test it again later in Settings.', wEmpty: 'Paste the key first.',
  wLater: 'Continue without a key for now', wPrivate: '🔒 The key stays only on this PC in your own folder and is never shared.',
  wOpened: 'Google AI Studio opened in your browser. Copy the key and come back here.',
  howTitle: 'How to invite others',
  howSteps: ['In Google Drive, right-click the "Zoe Shared" folder → Share → add their emails as Editor.',
             'They open "Shared with me" in Google Drive, right-click the folder → Organize → Add shortcut → My Drive.',
             'Then in their Zoe: Settings → Shared learning → Choose another folder → My Drive → Zoe Shared.'],
  connectedTo: 'Connected:', syncNow: 'Sync now', leave: 'Leave',
  confirmLeave: 'Leave the shared folder? Others\' learning will no longer be used; your own learning stays.',
  myName: 'Name others will see', myNameSub: 'If empty, only a number is shown',
  shareCmd: 'Share my command learning', shareCmdSub: 'Private parts removed: "note rakho ..." is shared only as "note rakho"',
  shareSkills: 'Share my skills and routines', shareSkillsSub: 'Anything with phone numbers or personal folder paths is left out',
  shareMemory: 'Share my Gemini conversation memory', shareMemorySub: 'Conversations with numbers, emails, passwords or links are left out',
  useShared: 'Use what others have learned', useSharedSub: 'When off, only your own learning is used',
  peopleTitle: 'People sharing learning', noPeople: 'Nobody else has joined yet.', fromOthers: 'Received from others',
  stEx: 'examples', stSk: 'skills', stRo: 'routines', stMe: 'memories', lastSync: 'Last sync:', synced: 'Synced ✓',
  sharedSkillsTitle: 'Skills shared by others 👥', sharedRoutinesTitle: 'Routines shared by others 👥', by: n => `from ${n}`,
  whereTitle: 'Where your data lives', whereLead: 'Learning, chats, notes and settings all live in one folder. On Google Drive it takes no space on this PC, and another PC can use the same Zoe.',
  nowAt: 'Now at:', sizeIs: 'Total size:', onThisPc: 'On this PC', movedTo: 'Moved',
  moveHere: 'Move here', pickOther: 'Choose another folder…', backToPc: 'Bring back to this PC', free: 'free',
  googleHint: 'Don\'t see Google Drive? Install "Google Drive for desktop" on this PC and sign in, then reopen this page.',
  confirmMove: p => `Move all data here?\n${p}\n\n${NAME} will restart once.`,
  confirmExisting: p => `This folder already has ${NAME} data (maybe from another PC):\n${p}\n\nUse that data? This PC's current data stays where it is.`,
  moving: 'Moving…', restarting: `Moved ✓ ${NAME} is restarting…`, missingAt: '⚠️ Data folder not found:',
  updateAvail: v => `🎁 Version ${v} is available`, updateSub: 'Updating keeps your learning, chats and settings as they are.',
  updateBtn: 'Update', updating: 'Downloading the new version… Zoe closes and reopens by itself when it is done.',
  autostartLbl: 'Start Zoe with Windows', autostartSub: 'Starts quietly next to the clock so reminders are never missed',
  quitLbl: `Quit ${NAME} completely`, quitSub: 'Reminders stop too; double-click the desktop icon to start again',
  quitBtn: 'Quit', confirmQuit: `Quit ${NAME}?`, quitDone: `${NAME} has stopped. You can close this window.`,
  upcoming: 'Upcoming reminders', recent: 'Recent', noNotifs: 'No notifications.', clearAll: 'Clear all',
  cancelReminder: 'Cancel reminder', inMin: m => `in ${m} min`, inSec: s => `in ${s} sec`, inHour: h => `in ${h} h`,
  ago: t => t, justNow: 'just now', minAgo: m => `${m} min ago`, hourAgo: h => `${h} h ago`,
});

// ---------- This computer's preferences (theme, text size, etc.) ----------
const PREFS = Object.assign({theme: 'dark', size: 'm', enterSends: true, autoSpeak: true, toasts: true},
                            JSON.parse(store('prefs') || '{}'));
function savePrefs() { store('prefs', JSON.stringify(PREFS)); applyPrefs(); }
function applyPrefs() {
  document.documentElement.dataset.theme = PREFS.theme === 'light' ? 'light' : 'dark';
  document.documentElement.style.setProperty('--fs', {s: '14.5px', m: '16px', l: '18px'}[PREFS.size] || '16px');
}
applyPrefs();

// The text box: grows by itself, sends with Enter/Ctrl+Enter
function grow() { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 160) + 'px'; }
input.addEventListener('input', grow);
input.addEventListener('keydown', e => {
  if (e.key !== 'Enter' || e.isComposing) return;
  const send = PREFS.enterSends ? !e.shiftKey && !e.ctrlKey : e.ctrlKey;
  if (send) { e.preventDefault(); $('f').requestSubmit(); }
});
$('f').addEventListener('submit', () => setTimeout(grow, 0));

// ---------- Small helpers ----------
function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  Object.entries(attrs || {}).forEach(([k, v]) => {
    if (k === 'class') e.className = v; else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e[k] = v; else e.setAttribute(k, v);
  });
  kids.flat().forEach(k => k != null && e.append(k));
  return e;
}
function toggle(on, onchange, label) {
  const b = el('button', {type: 'button', class: 'toggle', role: 'switch', 'aria-checked': String(!!on), 'aria-label': label || ''});
  b.onclick = () => { const v = b.getAttribute('aria-checked') !== 'true'; b.setAttribute('aria-checked', String(v)); onchange(v); };
  return b;
}
function seg(options, value, onchange) {
  const wrap = el('div', {class: 'seg', role: 'group'});
  options.forEach(([v, label]) => {
    const b = el('button', {type: 'button', 'aria-pressed': String(v === value), text: label});
    b.onclick = () => { wrap.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', 'false'));
                        b.setAttribute('aria-pressed', 'true'); onchange(v); };
    wrap.append(b);
  });
  return wrap;
}
function row(title, sub, ...controls) {
  return el('div', {class: 'row'}, el('div', {class: 'lbl'}, el('b', {text: title}), sub ? el('span', {text: sub}) : null),
            el('div', {class: 'ctl'}, ...controls));
}
function flash(node, text) { node.textContent = text; setTimeout(() => { if (node.textContent === text) node.textContent = ''; }, 2500); }
async function getJSON(url) { return (await fetch(url + (url.includes('?') ? '&' : '?') + 'lang=' + UI, {cache: 'no-store'})).json(); }
function since(iso) {
  const sec = Math.round((Date.now() - new Date(iso).getTime()) / 1000);
  if (sec < 60) return L('justNow');
  if (sec < 3600) return L('minAgo')(Math.round(sec / 60));
  if (sec < 86400) return L('hourAgo')(Math.round(sec / 3600));
  return new Date(iso).toLocaleDateString(UI === 'bn' ? 'bn-BD' : 'en-GB', {day: 'numeric', month: 'short'});
}
function until(iso) {
  const sec = Math.max(0, Math.round((new Date(iso).getTime() - Date.now()) / 1000));
  if (sec < 60) return L('inSec')(sec);
  if (sec < 3600) return L('inMin')(Math.round(sec / 60));
  return L('inHour')(Math.round(sec / 360) / 10);
}

// ---------- Settings ----------
const TABS = ['General', 'Zoe', 'Notif', 'Manage', 'Phone', 'Shared', 'Notes', 'Data', 'About'];
let currentTab = 'General';
function openSettings(tab) {
  currentTab = tab || currentTab;
  $('settings').classList.add('open'); document.body.classList.remove('side-open');
  renderTabs(); renderTab();
}
function closeSettings() { $('settings').classList.remove('open'); }
function renderTabs() {
  const nav = $('tabs'); nav.innerHTML = '';
  nav.append(el('h3', {text: L('settings')}));
  TABS.forEach(t => {
    const b = el('button', {type: 'button', role: 'tab', 'aria-selected': String(t === currentTab), text: L('tab' + t)});
    b.onclick = () => { currentTab = t; renderTabs(); renderTab(); };
    nav.append(b);
  });
}
async function renderTab() {
  const body = $('tabBody'); body.innerHTML = '';
  const head = (title, lead) => body.append(el('h4', {text: title}), lead ? el('p', {class: 'lead', text: lead}) : '');
  if (currentTab === 'General') {
    head(L('tabGeneral'), L('leadGeneral'));
    body.append(
      row(L('uiLang'), '', seg([['bn', 'বাংলা'], ['en', 'English']], UI, v => { UI = v; store('uilang', UI); applyLanguage(); renderTabs(); renderTab(); })),
      row(L('theme'), '', seg([['dark', L('themeDark')], ['light', L('themeLight')]], PREFS.theme, v => { PREFS.theme = v; savePrefs(); })),
      row(L('textSize'), '', seg([['s', L('sizeS')], ['m', L('sizeM')], ['l', L('sizeL')]], PREFS.size, v => { PREFS.size = v; savePrefs(); })),
      row(L('enterSend'), L('enterSendSub'), toggle(PREFS.enterSends, v => { PREFS.enterSends = v; savePrefs(); }, L('enterSend'))),
      row(L('autoSpeak'), L('autoSpeakSub'), toggle(PREFS.autoSpeak, v => { PREFS.autoSpeak = v; savePrefs(); }, L('autoSpeak'))),
    );
    const s = await getJSON('/settings');
    if ((s.browsers || []).length) {
      const pick = el('select', {'aria-label': L('browserLbl')},
        el('option', {value: '', text: L('browserDefault')}),
        ...s.browsers.map(b => el('option', {value: b.code, text: b.name})));
      pick.value = s.browser || '';
      const prof = el('select', {'aria-label': L('profileLbl')});
      const profRow = row(L('profileLbl'), L('profileSub'), prof);
      const fillProfiles = () => {
        const b = s.browsers.find(x => x.code === pick.value);
        prof.replaceChildren(el('option', {value: '', text: L('profileLast')}),
          ...((b && b.profiles) || []).map(p => el('option', {value: p.dir, text: p.email ? `${p.name} · ${p.email}` : p.name})));
        prof.value = (b && s.browser === b.code) ? (s.browser_profile || '') : '';
        profRow.style.display = b && b.profiles.length ? '' : 'none';
      };
      pick.onchange = async () => { s.browser = pick.value; s.browser_profile = '';
        await post('/settings', {changes: {browser: pick.value, browser_profile: ''}}); fillProfiles(); };
      prof.onchange = async () => { s.browser_profile = prof.value; await post('/settings', {changes: {browser_profile: prof.value}}); };
      body.append(row(L('browserLbl'), L('browserSub'), pick), profRow);
      fillProfiles();
    }
    if (s.windows) {
      const wakeNote = el('span', {class: 'saved'});
      const showWake = async () => {
        await new Promise(r => setTimeout(r, 2500));
        const w = await getJSON('/wake');
        wakeNote.textContent = w.status === 'listening' ? L('wakeOn') : w.status === 'error' ? '⚠️ ' + w.error : w.status === 'off' ? '' : L('wakeStarting');
      };
      body.append(row(L('wakeLbl'), L('wakeSub'), toggle(s.wake_word, async v => {
        await post('/settings', {changes: {wake_word: v}}); setWake(v); wakeNote.textContent = v ? L('wakeStarting') : ''; if (v) showWake(); }, L('wakeLbl')), wakeNote));
      if (s.wake_word) showWake();
    }
    if (s.windows) {
      const note = el('span', {class: 'saved'});
      body.append(
        row(L('autostartLbl'), L('autostartSub'), toggle(s.autostart, async v => {
          const r = await post('/app/autostart', {enabled: v}); if (!r.ok) flash(note, '⚠️ ' + r.error); }, L('autostartLbl')), note),
        row(L('quitLbl'), L('quitSub'), el('button', {type: 'button', class: 'ghost danger', text: L('quitBtn'), onclick: async () => {
          if (!confirm(L('confirmQuit'))) return;
          try { await post('/app/quit', {}); } catch (e) {}
          document.body.innerHTML = ''; document.body.append(el('p', {class: 'muted', style: 'margin:auto;font-size:18px', text: L('quitDone')}));
        }})),
      );
    }
    return;
  }
  if (currentTab === 'Zoe') {
    head(L('tabZoe'), L('leadZoe'));
    const s = await getJSON('/settings');
    const setServer = async changes => post('/settings', {changes});
    const nameIn = el('input', {type: 'text', maxlength: '24', value: s.assistant_name});
    const nameOk = el('span', {class: 'saved'});
    const keyIn = el('input', {type: 'password', placeholder: L('keyPh'), autocomplete: 'off'});
    const keyInfo = el('span', {class: 'saved', text: s.has_key ? L('keySaved') + s.key_hint : L('noKey')});
    const testOut = el('span', {class: 'saved'});
    const voiceSel = el('select', {});
    s.voices.forEach(v => voiceSel.append(el('option', {value: v, text: v})));
    voiceSel.value = s.speech_voice;
    voiceSel.onchange = () => setServer({speech_voice: voiceSel.value});
    const previewBtn = el('button', {type: 'button', class: 'ghost', text: '🔊 ' + L('preview')});
    previewBtn.onclick = () => speak(L('previewText'), null);
    body.append(
      row(L('nameLbl'), L('nameSub'), nameIn, el('button', {type: 'button', class: 'ghost', text: L('save'), onclick: async () => {
        const r = await setServer({assistant_name: nameIn.value}); nameIn.value = r.assistant_name; flash(nameOk, L('saved'));
        setTimeout(() => location.reload(), 900);
      }}), nameOk),
      row(L('geminiOn'), L('geminiOnSub'), toggle(s.gemini_enabled, async v => { await setServer({gemini_enabled: v}); loadStatus(); }, L('geminiOn'))),
      row(L('keyLbl'), L('keySub'), keyIn, el('button', {type: 'button', class: 'ghost', text: L('save'), onclick: async () => {
        if (!keyIn.value.trim()) return;
        await post('/settings/key', {key: keyIn.value}); keyIn.value = '';
        const fresh = await getJSON('/settings'); keyInfo.textContent = L('keySaved') + fresh.key_hint; loadStatus();
      }}), keyInfo),
      row(L('test'), '', el('button', {type: 'button', class: 'ghost', text: L('test'), onclick: async () => {
        testOut.textContent = L('testing');
        const r = await post('/gemini/test', {});
        testOut.textContent = r.ok ? L('testOk') + r.model : L('testFail') + r.error; loadStatus();
      }}), testOut),
      row(L('voiceLbl'), L('voiceSub'), voiceSel, previewBtn),
      row(L('learnLbl'), L('learnSub'), toggle(s.auto_learn, v => setServer({auto_learn: v}), L('learnLbl'))),
    );
    return;
  }
  if (currentTab === 'Notif') {
    head(L('tabNotif'), L('leadNotif'));
    const s = await getJSON('/settings');
    const set = k => v => post('/settings', {changes: {[k]: v}});
    body.append(
      row(L('popupLbl'), '', toggle(s.reminder_popup, set('reminder_popup'), L('popupLbl'))),
      row(L('soundLbl'), '', toggle(s.reminder_sound, set('reminder_sound'), L('soundLbl'))),
      row(L('dndLbl'), L('dndSub'), toggle(s.dnd, set('dnd'), L('dndLbl'))),
      row(L('toastLbl'), L('toastSub'), toggle(PREFS.toasts, v => { PREFS.toasts = v; savePrefs(); }, L('toastLbl'))),
    );
    return;
  }
  if (currentTab === 'Manage' || currentTab === 'Notes') {
    const m = await getJSON('/manage');
    if (currentTab === 'Manage') {
      head(L('tabManage'), L('leadManage'));
      body.append(el('p', {class: 'sub', text: L('skillsTitle')}));
      if (!m.skills.length) body.append(el('p', {class: 'muted', text: L('noSkills')}));
      m.skills.forEach(k => body.append(el('div', {class: 'item-row'},
        el('div', {class: 'body'}, el('b', {text: k.name}), el('span', {text: `${k.type}: ${k.value}`})),
        el('button', {type: 'button', class: 'ghost danger', text: L('del'), onclick: async () => {
          if (!confirm(L('confirmDelSkill'))) return; await post('/skills/delete', {id: k.id}); loadIntents(); renderTab(); }}))));
      body.append(el('p', {class: 'sub', text: L('routinesTitle')}));
      if (!m.routines.length) body.append(el('p', {class: 'muted', text: L('noRoutines')}));
      m.routines.forEach(r => body.append(el('div', {class: 'item-row'},
        el('div', {class: 'body'}, el('b', {text: r.name}), el('span', {text: r.commands})),
        el('button', {type: 'button', class: 'ghost danger', text: L('del'), onclick: async () => {
          await post('/routines/delete', {name: r.name}); renderTab(); }}))));
      body.append(el('p', {class: 'sub', text: 'Colab'}), el('p', {class: 'muted', text: L('colabSub')}));
      const marks = {queued: '⏳', running: '▶', done: '✅', failed: '❌', cancelled: '⏹', opened: '📂'};
      (m.colab || []).slice().reverse().forEach(j => body.append(el('div', {class: 'item-row'},
        el('div', {class: 'body'}, el('b', {text: `${marks[j.status] || '•'} ${j.notebook}${j.runtime ? ' · ' + j.runtime.toUpperCase() : ''}`}),
          el('span', {text: [j.account || L('mainAccount'), L('st_' + j.status), j.note].filter(Boolean).join(' · ')})),
        ['queued', 'running'].includes(j.status) ? el('button', {type: 'button', class: 'ghost danger', text: L('stop'), onclick: async () => {
          await post('/colab/cancel', {id: j.id}); renderTab(); }}) : null)));
      (m.colab_accounts || []).forEach(a => body.append(el('div', {class: 'item-row'},
        el('div', {class: 'body'}, el('b', {text: '🌐 ' + (a || L('mainAccount'))}), el('span', {text: L('colabBrowser')})),
        el('button', {type: 'button', class: 'ghost', text: L('openSignin'), onclick: () => post('/colab/signin', {email: a})}))));
      const accIn = el('input', {type: 'text', placeholder: L('colabAccPh'), style: 'flex:1; min-width:0', 'aria-label': L('colabAccPh')});
      body.append(el('div', {class: 'ctl', style: 'display:flex; gap:8px; margin:4px 0 14px'}, accIn,
        el('button', {type: 'button', class: 'primary', text: L('openSignin'), onclick: async () => {
          await post('/colab/signin', {email: accIn.value}); setTimeout(renderTab, 1500); }})));
      body.append(el('p', {class: 'sub', text: L('contactsTitle')}), el('p', {class: 'muted', text: L('contactsSub')}));
      const PL = {instagram: 'Instagram', messenger: 'Messenger', whatsapp: 'WhatsApp', telegram: 'Telegram'};
      (m.contacts || []).forEach(c => body.append(el('div', {class: 'item-row'},
        el('div', {class: 'body'}, el('b', {text: '🔒 ' + c.name}),
          el('span', {text: Object.keys(PL).filter(k => c[k]).map(k => `${PL[k]}: ${c[k]}`).join(' · ')})),
        el('button', {type: 'button', class: 'ghost danger', text: L('del'), onclick: async () => {
          await post('/contacts/delete', {key: c.key}); renderTab(); }}))));
      const cName = el('input', {type: 'text', placeholder: L('cName'), style: 'flex:1; min-width:0', 'aria-label': L('cName')});
      const cPlat = el('select', {'aria-label': L('cPlatform')}, ...Object.entries(PL).map(([k, v]) => el('option', {value: k, text: v})));
      const cVal = el('input', {type: 'text', placeholder: L('cValue'), style: 'flex:1; min-width:0', 'aria-label': L('cValue')});
      body.append(el('div', {class: 'ctl', style: 'display:flex; gap:8px; margin:4px 0 14px; flex-wrap:wrap'}, cName, cPlat, cVal,
        el('button', {type: 'button', class: 'primary', text: L('factsAdd'), onclick: async () => {
          if (!cName.value.trim() || !cVal.value.trim()) return;
          await post('/contacts/add', {name: cName.value, platform: cPlat.value, value: cVal.value}); renderTab(); }})));
      body.append(el('p', {class: 'sub', text: L('factsTitle')}), el('p', {class: 'muted', text: L('factsSub')}));
      (m.facts || []).forEach(f => body.append(el('div', {class: 'item-row'},
        el('div', {class: 'body'}, el('span', {text: '🔒 ' + f.text})),
        el('button', {type: 'button', class: 'ghost danger', text: L('del'), onclick: async () => {
          await post('/facts/delete', {id: f.id}); renderTab(); }}))));
      const factIn = el('input', {type: 'text', placeholder: L('factsPh'), style: 'flex:1; min-width:0', 'aria-label': L('factsTitle')});
      const addFact = async () => { if (!factIn.value.trim()) return; await post('/facts/add', {text: factIn.value}); renderTab(); };
      factIn.onkeydown = e => { if (e.key === 'Enter') addFact(); };
      body.append(el('div', {class: 'ctl', style: 'display:flex; gap:8px; margin:4px 0 10px'}, factIn,
        el('button', {type: 'button', class: 'primary', text: L('factsAdd'), onclick: addFact})));
      body.append(el('p', {class: 'sub', text: L('schedTitle')}));
      if (!(m.schedules || []).length) body.append(el('p', {class: 'muted', text: L('noSched')}));
      (m.schedules || []).forEach(x => body.append(el('div', {class: 'item-row'},
        el('div', {class: 'body'}, el('b', {text: x.when}), el('span', {text: (x.kind === 'remind' ? '⏰ ' : '▶ ') + x.command})),
        el('button', {type: 'button', class: 'ghost danger', text: L('del'), onclick: async () => {
          await post('/schedules/delete', {id: x.id}); renderTab(); }}))));
      if ((m.shared_skills || []).length) {
        body.append(el('p', {class: 'sub', text: L('sharedSkillsTitle')}));
        m.shared_skills.forEach(k => body.append(el('div', {class: 'item-row'},
          el('div', {class: 'body'}, el('b', {text: k.name}), el('span', {text: `${k.type}: ${k.value}`}),
             el('div', {class: 'when', text: L('by')(k.owner)})))));
      }
      if ((m.shared_routines || []).length) {
        body.append(el('p', {class: 'sub', text: L('sharedRoutinesTitle')}));
        m.shared_routines.forEach(r => body.append(el('div', {class: 'item-row'},
          el('div', {class: 'body'}, el('b', {text: r.name}), el('span', {text: r.commands}),
             el('div', {class: 'when', text: L('by')(r.owner)})))));
      }
    } else {
      head(L('tabNotes'), L('leadNotes'));
      if (!m.notes.length) body.append(el('p', {class: 'muted', text: L('noNotes')}));
      m.notes.forEach((n, i) => {
        const match = n.match(/^\[([^\]]+)\]\s*(.*)$/);
        body.append(el('div', {class: 'item-row'},
          el('div', {class: 'body'}, el('b', {text: match ? match[2] : n}), match ? el('span', {text: match[1]}) : null),
          el('button', {type: 'button', class: 'ghost danger', text: L('del'), onclick: async () => {
            await post('/notes/delete', {index: i}); renderTab(); }})));
      });
      if (m.notes.length) body.append(el('button', {type: 'button', class: 'ghost danger', text: L('clearNotes'), onclick: async () => {
        if (!confirm(L('confirmClearNotes'))) return; await post('/data/clear', {what: 'notes'}); renderTab(); }}));
    }
    return;
  }
  if (currentTab === 'Shared') {
    head(L('tabShared'), L('leadShared'));
    const d = await getJSON('/shared');
    const status = el('div', {class: 'saved', style: 'margin:6px 0'});
    body.append(el('div', {class: 'item-row'}, el('div', {class: 'body'}, el('span', {text: L('neverShared')}))));
    const connect = async path => {
      if (!path) return;
      status.textContent = '…';
      const r = await post('/shared/connect', {path});
      if (r.ok) { loadIntents(); renderTab(); } else status.textContent = '⚠️ ' + (r.error || '');
    };
    const howTo = () => {
      body.append(el('p', {class: 'sub', text: L('howTitle')}));
      const ol = el('ol', {style: 'margin:0 0 8px; padding-left: 22px; font-size: 14px'});
      L('howSteps').forEach(t => ol.append(el('li', {text: t, style: 'margin:5px 0'})));
      body.append(ol);
    };
    const hubBox = () => {
      const urlIn = el('input', {type: 'text', placeholder: 'https://script.google.com/macros/s/…/exec', style: 'flex:1; min-width:0'});
      const hubMsg = el('span', {class: 'saved'});
      body.append(el('p', {class: 'sub', text: L('hubConnectTitle')}), el('p', {class: 'muted', text: L('hubConnectSub')}),
        el('div', {class: 'ctl', style: 'display:flex; gap:8px; align-items:center; margin-bottom:6px'}, urlIn,
          el('button', {type: 'button', class: 'primary', text: L('hubConnectBtn'), onclick: async () => {
            hubMsg.textContent = '…';
            const r = await post('/hub/connect', {url: urlIn.value});
            if (r.ok) { loadIntents(); renderTab(); } else hubMsg.textContent = '⚠️ ' + (r.error || ''); }})), hubMsg);
    };
    if (!d.folder) {
      hubBox();
      body.append(el('p', {class: 'sub', text: L('otherWay')}));
      if (d.missing) body.append(el('div', {class: 'item-row'}, el('div', {class: 'body'}, el('b', {text: L('sharedMissing')}), el('span', {text: d.configured}))));
      body.append(el('p', {class: 'muted', text: L('notConnected')}));
      const icons = {google: '☁️', onedrive: '☁️', drive: '💽'};
      d.places.filter(p => p.kind !== 'drive').forEach(p => body.append(el('div', {class: 'item-row'},
        el('div', {class: 'body'}, el('b', {text: `${icons[p.kind] || '📁'} ${p.label}`}), el('span', {text: p.path})),
        el('button', {type: 'button', class: 'ghost', text: L('connectHere'), onclick: () => connect(p.path)}))));
      body.append(el('button', {type: 'button', class: 'ghost', text: '📂 ' + L('pickOther'), onclick: async () => {
        const r = await post('/data/pick', {}); if (r.ok && r.path) connect(r.path); else if (!r.ok) status.textContent = '⚠️ ' + r.error; }}), status);
      if (!d.places.some(p => p.kind === 'google')) body.append(el('p', {class: 'muted', text: L('googleHint')}));
      howTo();
      return;
    }
    const st = d.settings;
    const set = k => async v => { await post('/settings', {changes: {[k]: v}}); };
    const nameIn = el('input', {type: 'text', maxlength: '30', value: st.contributor_name || ''});
    const nameOk = el('span', {class: 'saved'});
    const lastSync = d.last_import ? `${L('lastSync')} ${since(d.last_import)}` : '';
    body.append(
      el('div', {class: 'item-row'},
        d.hub ? el('div', {class: 'body'}, el('b', {text: L('hubOn')}), el('span', {text: L('hubOnSub')}),
                   el('div', {class: 'when', text: [lastSync, d.hub_people != null ? L('hubPeople')(d.hub_people) : ''].filter(Boolean).join(' · ')}))
              : el('div', {class: 'body'}, el('b', {text: L('connectedTo')}), el('span', {text: d.folder}),
                   el('div', {class: 'when', text: lastSync})),
        el('button', {type: 'button', class: 'ghost', text: L('syncNow'), onclick: async () => {
          status.textContent = '…'; const r = await post('/shared/sync', {});
          status.textContent = r.ok ? L('synced') : '⚠️ ' + r.error; loadIntents(); setTimeout(renderTab, 800); }}),
        el('button', {type: 'button', class: 'ghost danger', text: L('leave'), onclick: async () => {
          if (!confirm(L(d.hub ? 'confirmLeaveHub' : 'confirmLeave'))) return; await post('/shared/leave', {}); loadIntents(); renderTab(); }})),
      status,
      row(L('myName'), L('myNameSub'), nameIn, el('button', {type: 'button', class: 'ghost', text: L('save'), onclick: async () => {
        await post('/settings', {changes: {contributor_name: nameIn.value}}); flash(nameOk, L('saved')); }}), nameOk),
      row(L('shareCmd'), L('shareCmdSub'), toggle(st.share_commands, set('share_commands'), L('shareCmd'))),
      row(L('shareSkills'), L('shareSkillsSub'), toggle(st.share_skills, set('share_skills'), L('shareSkills'))),
      row(L('shareMemory'), L('shareMemorySub'), toggle(st.share_memory, set('share_memory'), L('shareMemory'))),
      row(L('useShared'), L('useSharedSub'), toggle(st.use_shared, async v => { await set('use_shared')(v); loadIntents(); }, L('useShared'))),
      el('p', {class: 'sub', text: L('fromOthers')}),
      el('div', {class: 'stats'}, ...[['examples', 'stEx'], ['skills', 'stSk'], ['routines', 'stRo'], ['memory', 'stMe']]
        .map(([k, label]) => el('div', {class: 'stat'}, el('strong', {text: (d[k] || 0).toLocaleString(UI === 'bn' ? 'bn-BD' : 'en')}),
                                el('span', {text: L(label)})))),
      el('p', {class: 'sub', text: L('peopleTitle')}),
    );
    if (!d.people.length) body.append(el('p', {class: 'muted', text: L('noPeople')}));
    d.people.forEach(p => body.append(el('div', {class: 'item-row'},
      el('div', {class: 'body'}, el('b', {text: '👤 ' + p.name}),
         el('span', {text: `${p.examples} ${L('stEx')} · ${p.skills} ${L('stSk')} · ${p.routines} ${L('stRo')} · ${p.memory} ${L('stMe')}`}),
         p.updated ? el('div', {class: 'when', text: since(p.updated)}) : null))));
    if (d.hub) {
      body.append(el('p', {class: 'sub', text: L('inviteTitle')}));
      if (d.invite) {
        const ok = el('span', {class: 'saved'});
        body.append(el('p', {class: 'muted', text: L('inviteSub')}),
          el('div', {class: 'item-row'}, el('div', {class: 'body'}, el('span', {text: d.invite, style: 'word-break:break-all'})),
            el('button', {type: 'button', class: 'primary', text: L('copyLink'), onclick: async () => {
              try { await navigator.clipboard.writeText(d.invite); } catch (e) {
                const t = el('textarea', {}); t.value = d.invite; document.body.append(t); t.select(); document.execCommand('copy'); t.remove(); }
              flash(ok, L('copied')); }})), ok);
      } else body.append(el('p', {class: 'muted', text: L('noInvite')}));
      await renderHubOwner(body, d);
    } else howTo();
    return;
  }
  if (currentTab === 'Phone') {
    head(L('tabPhone'), L('leadPhone'));
    let d = await getJSON('/phone');
    if (!d.hub) { body.append(el('p', {class: 'muted', text: L('phoneNoHub')})); return; }
    const area = el('div');
    const show = info => {
      area.replaceChildren();
      if (!info.link) {
        area.append(el('button', {type: 'button', class: 'primary', text: L('phoneStart'), onclick: async () => show(await post('/phone/new', {}))}));
        return;
      }
      const ok = el('span', {class: 'saved'});
      const state = el('p', {class: 'muted', text: info.connected ? L('phoneOk') : (info.error ? '⚠️ ' + info.error + ' ' + L('phoneHubOld') : L('phoneWait'))});
      area.append(el('p', {class: 'sub', text: L('phoneLinkLbl')}), el('p', {class: 'muted', text: L('phoneLinkSub')}),
        el('div', {class: 'item-row'}, el('div', {class: 'body'}, el('span', {text: info.link, style: 'word-break:break-all;font-size:12px'}))),
        el('div', {style: 'display:flex;gap:8px;flex-wrap:wrap;margin:8px 0'},
          el('button', {type: 'button', class: 'primary', text: L('phoneCopy'), onclick: async () => {
            try { await navigator.clipboard.writeText(info.link); } catch (e) {
              const t = el('textarea', {}); t.value = info.link; document.body.append(t); t.select(); document.execCommand('copy'); t.remove(); }
            flash(ok, L('copied')); }}),
          el('button', {type: 'button', class: 'ghost', text: L('phoneWa'), onclick: () => post('/open_link', {url: 'whatsapp://send?text=' + encodeURIComponent(info.link)})}),
          el('button', {type: 'button', class: 'ghost', text: L('phoneMail'), onclick: () => post('/open_link', {url: 'mailto:?subject=Zoe&body=' + encodeURIComponent(info.link)})}),
          ok),
        state, el('p', {class: 'muted', text: L('phoneCallHow')}),
        row(L('phoneReset'), L('phoneResetSub'), el('button', {type: 'button', class: 'ghost danger', text: L('phoneReset'), onclick: async () => {
          if (confirm(L('phoneConfirmReset'))) show(await post('/phone/new', {reset: true})); }})));
    };
    show(d);
    body.append(area);
    return;
  }
  if (currentTab === 'Data') {
    head(L('tabData'), L('leadData'));
    await renderWhere(body);
    const result = el('span', {class: 'saved'});
    const clear = (what, then) => async () => {
      if (!confirm(L('confirmClear'))) return;
      const r = await post('/data/clear', {what}); flash(result, r.ok ? L('done') : '⚠️');
      if (then) then();
    };
    body.append(
      row(L('exportLbl'), L('exportSub'), el('a', {class: 'ghost', href: '/data/export', download: '', text: L('exportBtn'),
                                                  style: 'text-decoration:none'})),
      row(L('folderLbl'), '', el('button', {type: 'button', class: 'ghost', text: L('folderBtn'), onclick: () => post('/data/open', {})})),
      row(L('clearChats'), L('clearChatsSub'), el('button', {type: 'button', class: 'ghost danger', text: L('clearBtn'),
          onclick: clear('chats', () => { startNewChat(); loadChats(); })})),
      row(L('clearMemory'), L('clearMemorySub'), el('button', {type: 'button', class: 'ghost danger', text: L('clearBtn'), onclick: clear('memory', loadStatus)})),
      row(L('clearHabits'), L('clearHabitsSub'), el('button', {type: 'button', class: 'ghost danger', text: L('clearBtn'), onclick: clear('habits', loadChips)})),
      row(L('clearNotifs'), '', el('button', {type: 'button', class: 'ghost danger', text: L('clearBtn'), onclick: clear('notifications', loadNotifs)})),
      row(L('resetLearning'), L('resetLearningSub'), el('button', {type: 'button', class: 'ghost danger', text: L('resetBtn'), onclick: clear('learning', loadIntents)})),
      result,
    );
    return;
  }
  if (currentTab === 'About') {
    const a = await getJSON('/about');
    const maker = el('span', {class: 'maker', text: MAKERS[makerIndex]});
    body.append(
      el('div', {class: 'about-hero'}, el('img', {class: 'orb', src: '/logo.svg', alt: ''}),
         el('div', {}, el('h4', {text: a.name}), el('div', {class: 'muted', text: `${L('version')} ${a.version}`}),
            el('p', {class: 'credit', style: 'margin:6px 0 0'}, el('span', {class: 'creditLabel', text: L('credit')}), ' ', maker))),
      ...(a.update ? [el('div', {class: 'item-row'},
        el('div', {class: 'body'}, el('b', {text: L('updateAvail')(a.update.version)}), el('span', {text: L('updateSub')})),
        el('button', {type: 'button', class: 'primary', text: L('updateBtn'), onclick: async e => {
          await post('/app/update', {}); e.target.replaceWith(el('span', {class: 'saved', text: L('updating')})); }}))] : []),
      el('p', {text: L('aboutText')}),
      el('div', {class: 'stats'},
         ...[['examples', 'stExamples'], ['kinds', 'stKinds'], ['skills', 'stSkills'], ['routines', 'stRoutines'],
             ['chats', 'stChats'], ['memory', 'stMemoryN'], ['notes', 'stNotes']]
           .map(([k, label]) => el('div', {class: 'stat'}, el('strong', {text: (a[k] ?? 0).toLocaleString(UI === 'bn' ? 'bn-BD' : 'en')}),
                                   el('span', {text: L(label)})))),
      el('p', {class: 'path'}, L('dataAt') + ' ', el('code', {text: a.folder})),
      el('p', {class: 'path', text: L('techLine')}),
    );
    const results = el('div');
    body.append(el('p', {class: 'sub', text: L('checkTitle')}), el('p', {class: 'muted', text: L('checkSub')}),
      el('button', {type: 'button', class: 'primary', text: L('checkBtn'), onclick: async e => {
        e.target.disabled = true; results.replaceChildren(el('p', {class: 'muted', text: L('checking')}));
        const browserChecks = [];
        browserChecks.push({name: L('chkVoice'), ok: Speech ? true : false, detail: Speech ? L('chkVoiceOk') : L('noVoice'), fix: ''});
        try {
          const mic = await navigator.permissions.query({name: 'microphone'});
          browserChecks.push({name: L('chkMic'), ok: mic.state === 'denied' ? false : mic.state === 'granted' ? true : null,
            detail: L('mic_' + mic.state), fix: mic.state === 'denied' ? L('micFix') : ''});
        } catch (err) {}
        const r = await post('/selfcheck', {});
        results.replaceChildren();
        [...(r.items || []), ...browserChecks].forEach(it => results.append(el('div', {class: 'check-row'},
          el('span', {text: it.ok ? '✅' : it.ok === null ? '⚠️' : '❌'}),
          el('div', {}, el('b', {text: it.name + ': '}), el('span', {text: it.detail}),
             it.fix && it.ok !== true ? el('div', {class: 'fix', text: '→ ' + it.fix}) : null))));
        e.target.disabled = false;
      }}), results);
  }
}
// ---------- Data location ----------
function fmtSize(bytes) {
  if (bytes == null) return '';
  const units = ['B', 'KB', 'MB', 'GB', 'TB']; let i = 0;
  while (bytes >= 1024 && i < units.length - 1) { bytes /= 1024; i++; }
  return bytes.toLocaleString(UI === 'bn' ? 'bn-BD' : 'en', {maximumFractionDigits: 1}) + ' ' + units[i];
}
async function waitAndReload(status) {
  status.textContent = L('restarting');
  await new Promise(r => setTimeout(r, 2500));
  for (let i = 0; i < 40; i++) {
    try { const r = await fetch('/status', {cache: 'no-store'}); if (r.ok) { location.reload(); return; } } catch (e) {}
    await new Promise(r => setTimeout(r, 1000));
  }
}
async function moveTo(path, status) {
  if (!path || !confirm(L('confirmMove')(path))) return;
  status.textContent = L('moving');
  let r = await post('/data/move', {path});
  if (r.existing) {
    if (!confirm(L('confirmExisting')(r.dest))) { status.textContent = ''; return; }
    r = await post('/data/move', {path, use_existing: true});
  }
  if (r.ok) waitAndReload(status); else status.textContent = '⚠️ ' + (r.error || '');
}
async function renderWhere(body) {
  const d = await getJSON('/data/location');
  const status = el('div', {class: 'saved', style: 'margin:6px 0'});
  body.append(el('p', {class: 'sub', text: L('whereTitle')}), el('p', {class: 'lead', text: L('whereLead')}));
  if (d.missing) body.append(el('div', {class: 'item-row'}, el('div', {class: 'body'}, el('b', {text: L('missingAt')}), el('span', {text: d.missing}))));
  body.append(el('div', {class: 'item-row'}, el('div', {class: 'body'},
    el('b', {text: `${L('nowAt')} ${d.moved ? L('movedTo') : L('onThisPc')}`}), el('span', {text: d.current}),
    el('div', {class: 'when', text: `${L('sizeIs')} ${fmtSize(d.size)}`})),
    d.moved ? el('button', {type: 'button', class: 'ghost', text: L('backToPc'), onclick: () => moveTo(d.local_home, status)}) : null));
  const icons = {google: '☁️', onedrive: '☁️', drive: '💽'};
  d.places.filter(p => !d.current.toLowerCase().startsWith(p.path.toLowerCase()))   // Leave out where it is now
   .forEach(p => body.append(el('div', {class: 'item-row'},
    el('div', {class: 'body'}, el('b', {text: `${icons[p.kind] || '📁'} ${p.label}`}), el('span', {text: p.path}),
       p.free != null ? el('div', {class: 'when', text: `${fmtSize(p.free)} ${L('free')}`}) : null),
    el('button', {type: 'button', class: 'ghost', text: L('moveHere'), onclick: () => moveTo(p.path, status)}))));
  if (d.windows) {
    body.append(el('button', {type: 'button', class: 'ghost', text: '📂 ' + L('pickOther'), onclick: async () => {
      const r = await post('/data/pick', {}); if (r.ok && r.path) moveTo(r.path, status); else if (!r.ok) status.textContent = '⚠️ ' + r.error; }}));
    if (!d.places.some(p => p.kind === 'google')) body.append(el('p', {class: 'muted', text: L('googleHint')}));
  }
  body.append(status, el('p', {class: 'sub', text: L('tabData')}));
}

$('settingsBtn').onclick = () => openSettings();
$('sideSettings').onclick = () => openSettings('General');
$('sideAbout').onclick = () => openSettings('About');
$('settingsClose').onclick = closeSettings;
$('settings').onclick = e => { if (e.target.id === 'settings') closeSettings(); };

// ---------- Notifications ----------
const seenNotifs = new Set(); let firstNotifLoad = true;
const KIND_ICON = {reminder: '⏰', learned: '🧠', system: '📡'};
async function loadNotifs() {
  let data;
  try { data = await getJSON('/notifications'); } catch (e) { return; }
  $('badge').textContent = data.unread ? (data.unread > 9 ? '9+' : String(data.unread)) : '';
  data.items.forEach(n => {
    if (!seenNotifs.has(n.id)) {
      seenNotifs.add(n.id);
      if (!firstNotifLoad && !n.read && PREFS.toasts) toast(n);
    }
  });
  firstNotifLoad = false;
  if ($('notifs').classList.contains('open')) renderNotifs(data);
  return data;
}
function toast(n) {
  const t = el('div', {class: 'toast'}, el('b', {text: `${KIND_ICON[n.kind] || '🔔'} ${n.title}`}), n.text ? el('span', {text: n.text}) : null);
  $('toasts').append(t); setTimeout(() => t.remove(), n.kind === 'reminder' ? 12000 : 6000);
}
function renderNotifs(data) {
  const p = $('notifs'); p.innerHTML = '';
  p.append(el('div', {class: 'panel-head'}, el('h3', {text: L('notifications')}),
    data.items.length ? el('button', {type: 'button', class: 'link', text: L('clearAll'), onclick: async () => {
      await post('/data/clear', {what: 'notifications'}); renderNotifs(await loadNotifs()); }}) : null));
  if (data.reminders.length) {
    p.append(el('div', {class: 'sub', text: L('upcoming')}));
    data.reminders.forEach(r => p.append(el('div', {class: 'note-row'},
      el('div', {class: 'ic', text: '⏰'}),
      el('div', {class: 'body'}, el('b', {text: r.note || r.message}), el('span', {class: 'when', text: until(r.due)})),
      el('button', {type: 'button', class: 'x', title: L('cancelReminder'), 'aria-label': L('cancelReminder'), text: '✕',
        onclick: async () => { await post('/reminders/cancel', {id: r.id}); renderNotifs(await loadNotifs()); }}))));
  }
  p.append(el('div', {class: 'sub', text: L('recent')}));
  if (!data.items.length) p.append(el('p', {class: 'muted', text: L('noNotifs')}));
  data.items.forEach(n => p.append(el('div', {class: 'note-row' + (n.read ? '' : ' unread')},
    el('div', {class: 'ic', text: KIND_ICON[n.kind] || '🔔'}),
    el('div', {class: 'body'}, el('b', {text: n.title}), n.text ? el('span', {text: n.text}) : null,
       el('div', {class: 'when', text: since(n.time)})))));
}
$('bell').onclick = async e => {
  e.stopPropagation();
  const p = $('notifs');
  if (p.classList.toggle('open')) {
    const data = await loadNotifs(); if (data) renderNotifs(data);
    await post('/notifications/read', {}); $('badge').textContent = '';
  }
};
document.addEventListener('click', e => { const p = $('notifs'); if (p.classList.contains('open') && !p.contains(e.target)) p.classList.remove('open'); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') { $('notifs').classList.remove('open'); closeSettings(); } });
loadNotifs(); setInterval(loadNotifs, 5000);

// Show the creator's name in rotation (Shawon / Hisam)
let makerIndex = Math.floor(Math.random() * MAKERS.length);
const makers = () => document.querySelectorAll('.maker');
makers().forEach(e => e.textContent = MAKERS[makerIndex]);
const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
if (MAKERS.length > 1) setInterval(() => {
  makerIndex = (makerIndex + 1) % MAKERS.length;
  if (calm) { makers().forEach(e => e.textContent = MAKERS[makerIndex]); return; }
  makers().forEach(e => e.classList.add('swap'));
  setTimeout(() => makers().forEach(e => { e.textContent = MAKERS[makerIndex]; e.classList.remove('swap'); }), 350);
}, 5000);

applyLanguage();
maybeWelcome();
loadChats().then(() => { const last = store('chat'); if (last && CHATS.some(c => c.id === last)) openChat(last); });
setInterval(loadStatus, 20000);
setInterval(loadChips, 10 * 60 * 1000);
</script></body></html>"""


# ------------------------------------------------------------------
# Shared learning: learn from everyone's use, but nobody's personal data
# shared folder/
# zoe_shared.json                  ← marker
# contributors/<id>/             ← each person writes only to their own folder (so nobody's learning gets erased)
#        profile.json  examples.csv  skills.json  routines.json  memory.jsonl
# ------------------------------------------------------------------
SHARED_MARK = "zoe_shared.json"
PRIVATE_RE = re.compile(r"\d{4,}|@|https?://|www\.|\.com\b|password|passcode|\bpin\b|\botp\b|পাসওয়ার্ড|পিন|ওটিপি|"
                        r"পাসকোড|bkash|nagad|বিকাশ|নগদ|card|কার্ড|account|অ্যাকাউন্ট|\+88", re.I)
PAYLOAD_INTENTS = {"take_note", "google_search", "youtube_play", "type_text", "open_chat", "message_person", "find_file"}   # Their contents (notes, searches) are never shared
SHARED_CACHE = {"stamp": None, "data": None}
SYNC_STATE = {"last_export": None, "last_import": None, "exported": "", "error": ""}


def hub_url():
    """Online hub address: from the installer, or the one set in settings."""
    if setting("hub_off"):
        return ""
    return (setting("hub_url") or read_json(HUB_FILE, {}).get("url", "") or "").strip()


def shared_dir():
    if hub_url():                                   # With a hub: keep others' learning in this PC's hub_cache
        os.makedirs(os.path.join(HUB_DIR, "contributors"), exist_ok=True)
        if not os.path.exists(os.path.join(HUB_DIR, SHARED_MARK)):
            write_json(os.path.join(HUB_DIR, SHARED_MARK), {"app": "Zoe", "format": 1, "hub": True})
        return HUB_DIR
    folder = setting("shared_folder")
    if folder and os.path.exists(os.path.join(folder, SHARED_MARK)):
        return folder
    return None


def contributor_id():
    cid = setting("contributor_id")
    if not cid:
        import uuid
        cid = uuid.uuid4().hex[:12]
        update_settings({"contributor_id": cid})
    return cid


def looks_private(text):
    return bool(PRIVATE_RE.search(text or ""))


def sanitize_example(text, intent):
    """Strip personal parts before sharing. None if it isn't shareable."""
    text = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not text:
        return None
    if intent in PAYLOAD_INTENTS:                      # "note rakho bank pin 1234" → "note rakho"
        kept = [w for w in text.split() if w in FILLER]
        return " ".join(kept) or None
    if intent == "set_reminder":                       # "10 min por rahim ke call" → "10 min por"
        kept = [w for w in text.translate(BN_DIGITS).split() if w in REMINDER_WORDS or re.fullmatch(r"\d{1,3}", w)]
        return " ".join(kept) if len(kept) >= 2 else None
    if looks_private(text) or len(text) > 120:
        return None
    return text


def skill_shareable(skill):
    value = skill.get("value", "")
    if looks_private(value) or looks_private(skill.get("name", "")):
        return False
    if skill.get("type") == "open_path":               # Not personal folder/file paths, only "whatsapp:"-style ones
        return bool(re.fullmatch(r"[a-z][a-z0-9+.-]*:(//)?", value.strip().lower()))
    return True


def base_examples():
    """First-day examples (everyone has these already, no need to share)."""
    for path in (BACKUP_FILE, os.path.join(BUNDLE, "commands.csv")):
        if os.path.exists(path) and os.path.abspath(path) != os.path.abspath(DATA_FILE):
            try:
                with open(path, encoding="utf-8") as f:
                    return {((r.get("text") or "").strip().lower(), (r.get("intent") or "").strip()) for r in csv.DictReader(f)}
            except OSError:
                pass
    return set()


def export_shared(force=False):
    """Write this user's learning (personal parts stripped) into their own folder in the shared folder."""
    folder = shared_dir()
    if not folder:
        return False
    cid = contributor_id()
    current = settings()
    mine = os.path.join(folder, "contributors", cid)
    os.makedirs(mine, exist_ok=True)

    skills = {}
    if current["share_skills"]:
        skills = {k: {"name": v["name"], "type": v["type"], "value": v["value"]}
                  for k, v in custom_skills().items() if skill_shareable(v)}
    examples = []
    if current["share_commands"] and os.path.exists(DATA_FILE):
        base = base_examples() | {(q, "chat") for q in SEED_CHAT} | {(q, "creator") for q in SEED_CREATOR} | \
            {(q, "greeting") for q in SEED_SMALLTALK} | {(q, "close_app") for q in SEED_CLOSE} | {(q, "shutdown") for q in SEED_SHUTDOWN} | \
            {(q, intent) for intent, examples in SEED_INTENTS.items() for q in examples}
        for text, intent in read_examples():
            if (text, intent) in base or "." in intent:            # First-day skills, or other people's — skip
                continue
            if intent.startswith("custom_"):
                if intent not in skills:
                    continue
                intent = f"{cid}.{intent}"                          # An id that's different for everyone
            elif intent == "chat" and (not current["share_memory"] or PERSONAL_RE.search(text)):
                continue
            clean = sanitize_example(text, intent.split(".")[-1])
            if clean:
                examples.append((clean, intent))
    shared_routines = {}
    if current["share_skills"]:
        shared_routines = {k: v for k, v in routines().items() if not looks_private(k + " " + v)}
    memory = []
    if current["share_memory"] and os.path.exists(CONVO_FILE):
        with open(CONVO_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not looks_private(row.get("q", "")) and not looks_private(row.get("a", "")) and \
                        not PERSONAL_RE.search(row.get("q", "")):                   # Personal questions are never shared
                    memory.append({"q": row["q"], "a": row["a"]})
        memory = memory[-2000:]

    import io
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["text", "intent"])
    writer.writerows(sorted(set(examples)))
    payload = {
        "examples.csv": buffer.getvalue(),
        "skills.json": json.dumps(skills, ensure_ascii=False, indent=1),
        "routines.json": json.dumps(shared_routines, ensure_ascii=False, indent=1),
        "memory.jsonl": "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in memory),
    }
    fingerprint = json.dumps(payload, sort_keys=True) + current["contributor_name"]
    if fingerprint == SYNC_STATE["exported"] and not force:
        return True                                                # Nothing changed, don't write to Drive for no reason
    for filename, content in payload.items():
        with open(os.path.join(mine, filename), "w", encoding="utf-8", newline="") as f:
            f.write(content)
    write_json(os.path.join(mine, "profile.json"), {
        "name": current["contributor_name"] or "", "updated": datetime.datetime.now().isoformat(timespec="seconds"),
        "examples": len(set(examples)), "skills": len(skills), "routines": len(shared_routines), "memory": len(memory)})
    SYNC_STATE.update(exported=fingerprint, last_export=datetime.datetime.now().isoformat(timespec="seconds"))
    return True


def shared_data():
    """Read everyone else's shared learning (re-read only when it changes)."""
    empty = {"examples": [], "skills": {}, "routines": {}, "memory": [], "people": [], "stamp": None}
    folder = shared_dir()
    if not folder:
        return empty
    root = os.path.join(folder, "contributors")
    me = setting("contributor_id")
    try:
        people = [d for d in os.listdir(root) if d != me and os.path.isdir(os.path.join(root, d))]
    except OSError:
        return empty
    stamp = []
    for person in sorted(people):
        for filename in ("examples.csv", "skills.json", "routines.json", "memory.jsonl", "profile.json"):
            try:
                stat = os.stat(os.path.join(root, person, filename))
                stamp.append((person, filename, stat.st_size, int(stat.st_mtime)))
            except OSError:
                pass
    stamp = tuple(stamp)
    if SHARED_CACHE["stamp"] == stamp and SHARED_CACHE["data"]:
        return SHARED_CACHE["data"]

    data = {"examples": [], "skills": {}, "routines": {}, "memory": [], "people": [], "stamp": stamp}
    for person in sorted(people):
        base = os.path.join(root, person)
        profile = read_json(os.path.join(base, "profile.json"), {})
        label = profile.get("name") or person[:6]
        data["people"].append({"id": person, "name": label, "updated": profile.get("updated", ""),
                               "examples": profile.get("examples", 0), "skills": profile.get("skills", 0),
                               "routines": profile.get("routines", 0), "memory": profile.get("memory", 0)})
        for key, skill in read_json(os.path.join(base, "skills.json"), {}).items():
            if isinstance(skill, dict) and skill.get("type") in SKILL_TYPES and skill_shareable(skill):
                data["skills"][f"{person}.{key}"] = dict(skill, owner=label)
        for routine_name, commands in read_json(os.path.join(base, "routines.json"), {}).items():
            if isinstance(commands, str):
                data["routines"].setdefault(routine_name.lower(), {"commands": commands, "owner": label})
        try:
            with open(os.path.join(base, "examples.csv"), encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    text, intent = (row.get("text") or "").strip().lower(), (row.get("intent") or "").strip()
                    if text and intent:
                        data["examples"].append((text, intent))
        except OSError:
            pass
        try:
            with open(os.path.join(base, "memory.jsonl"), encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        data["memory"].append((row["q"], row["a"]))
                    except (ValueError, KeyError):
                        continue
        except OSError:
            pass
    SHARED_CACHE.update(stamp=stamp, data=data)
    SYNC_STATE["last_import"] = datetime.datetime.now().isoformat(timespec="seconds")
    return data


def merged_examples():
    """Own examples + others' examples. On conflicting labels: own wins, otherwise majority vote."""
    own = read_examples()
    if not setting("use_shared"):
        return own
    shared = shared_data()
    known = set(INTENT_NAMES) | set(custom_skills()) | set(shared["skills"])
    own_texts = {t for t, _ in own}
    votes = {}
    for text, intent in shared["examples"]:
        if text in own_texts or intent not in known:
            continue
        votes.setdefault(text, Counter())[intent] += 1
    return own + [(text, counter.most_common(1)[0][0]) for text, counter in votes.items()]


def connect_shared(path):
    """Connect the shared folder: the existing one, otherwise create a new one called 'Zoe Shared'."""
    path = os.path.normpath(os.path.abspath(path))
    if os.path.exists(os.path.join(path, SHARED_MARK)):
        folder = path
    elif os.path.exists(os.path.join(path, "Zoe Shared", SHARED_MARK)):
        folder = os.path.join(path, "Zoe Shared")
    else:
        folder = path if os.path.basename(path).lower() == "zoe shared" else os.path.join(path, "Zoe Shared")
        os.makedirs(os.path.join(folder, "contributors"), exist_ok=True)
        write_json(os.path.join(folder, SHARED_MARK), {"app": "Zoe", "format": 1,
                                                      "created": datetime.datetime.now().isoformat(timespec="seconds")})
    update_settings({"shared_folder": folder})
    contributor_id()
    SHARED_CACHE.update(stamp=None, data=None)
    SYNC_STATE["exported"] = ""
    export_shared(force=True)
    try:
        publish_installer()
        check_for_update()
    except Exception:
        log_error()
    train()
    return folder


def leave_shared():
    update_settings({"shared_folder": ""})
    SHARED_CACHE.update(stamp=None, data=None)
    train()


def shared_info():
    folder = shared_dir()
    data = shared_data() if folder else {"people": [], "examples": [], "skills": {}, "routines": {}, "memory": []}
    hub = bool(hub_url())
    release = HUB_STATE["info"] if hub else None
    return {"folder": folder or "", "hub": hub, "hub_url": hub_url(),
            "invite": (release or {}).get("download") or "", "invite_page": (release or {}).get("page") or "",
            "hub_people": (release or {}).get("people"),
            "hub_owner": bool(hub and hub_admin_key()), "hub_has_owner": bool((release or {}).get("has_admin")),
            "configured": setting("shared_folder"), "missing": bool(setting("shared_folder")) and not folder and not hub,
            "people": data["people"], "examples": len(data["examples"]), "skills": len(data["skills"]),
            "routines": len(data["routines"]), "memory": len(data["memory"]),
            "last_export": SYNC_STATE["last_export"], "last_import": SYNC_STATE["last_import"],
            "error": SYNC_STATE["error"], "settings": settings(), "places": storage_places()}


def shared_sync_loop():
    """Every minute: push new local learning, pull others' new learning and retrain."""
    time.sleep(8)                                    # Sync for the first time shortly after startup
    while True:
        sync_shared_now()
        time.sleep(60)


def sync_shared_now():
    if not shared_dir():
        return False
    try:
        before = SHARED_CACHE["stamp"]
        if hub_url():
            hub_sync()
        else:
            export_shared()
            publish_installer()
        check_for_update()
        shared_data()
        if SHARED_CACHE["stamp"] != before and setting("use_shared"):
            train()
        SYNC_STATE["error"] = ""
        return True
    except Exception as error:
        SYNC_STATE["error"] = str(error)
        log_error()
        return False


# ------------------------------------------------------------------
# Always the newest version: the shared folder's installer part holds the newest Zoe
# ------------------------------------------------------------------
INSTALLER_FILES = ["app.py", "build_zoe_windows.bat", "uninstall_zoe_windows.bat", "zoe.ico"]


def version_tuple(text):
    return tuple(int(x) for x in re.findall(r"\d+", str(text))[:3]) or (0,)


def read_pointer(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            return f.read().strip()
    except OSError:
        return ""


def publish_installer():
    """If this Zoe is newer than the shared folder's, drop the new installer there so everyone gets the update."""
    folder = shared_dir()
    source = read_pointer(SOURCE_POINTER)
    if not folder or not source or not os.path.exists(os.path.join(source, "app.py")):
        return False
    target = os.path.join(folder, "installer")
    published = read_json(os.path.join(target, "version.json"), {}).get("version", "0")
    if version_tuple(APP_VERSION) <= version_tuple(published):
        return False
    if os.path.normcase(os.path.abspath(source)) == os.path.normcase(os.path.abspath(target)):
        return False
    os.makedirs(target, exist_ok=True)
    for filename in INSTALLER_FILES:
        if os.path.exists(os.path.join(source, filename)):
            shutil.copy2(os.path.join(source, filename), os.path.join(target, filename))
    # Starter examples: only sentences free of personal data
    starter = os.path.join(BUNDLE, "commands.csv") if os.path.exists(os.path.join(BUNDLE, "commands.csv")) else DATA_FILE
    rows = []
    with open(starter, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            intent = (row.get("intent") or "").strip()
            if intent in INTENT_NAMES:
                clean = sanitize_example(row.get("text", ""), intent)
                if clean:
                    rows.append((clean, intent))
    with open(os.path.join(target, "commands.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "intent"])
        writer.writerows(sorted(set(rows)))
    write_json(os.path.join(target, "version.json"), {
        "version": APP_VERSION, "published": datetime.datetime.now().isoformat(timespec="seconds"),
        "by": setting("contributor_name")})
    return True


def update_info():
    if hub_url():
        release = hub_release()
        if release and release.get("version") and release.get("download") and \
                version_tuple(release["version"]) > version_tuple(APP_VERSION):
            return {"version": release["version"], "by": "", "download": release["download"]}
        return None
    folder = shared_dir()
    if not folder:
        return None
    info = read_json(os.path.join(folder, "installer", "version.json"), {})
    if info and version_tuple(info.get("version")) > version_tuple(APP_VERSION):
        return {"version": info["version"], "by": info.get("by", ""),
                "script": os.path.join(folder, "installer", "build_zoe_windows.bat")}
    return None


def check_for_update():
    info = update_info()
    if info and setting("notified_version") != info["version"]:
        notify("system", (f"নতুন ভার্সন {info['version']} এসেছে", f"Version {info['version']} is available"),
               ("সেটিংস → পরিচিতি থেকে আপডেট করুন। আপনার শেখা আর ডেটা যেমন আছে তেমনই থাকবে।",
                "Update from Settings → About. Your learning and data stay as they are."))
        update_settings({"notified_version": info["version"]})
    return info


def start_update():
    info = update_info()
    if not info:
        return False
    if info.get("download"):                          # From the hub: download and run the new installer
        if UPDATE_STATE["state"] == "downloading":
            return True
        threading.Thread(target=download_and_install, args=(info,), daemon=True).start()
        return True
    if os.name != "nt":
        return False
    subprocess.Popen(["cmd", "/c", "start", "", info["script"]], cwd=os.path.dirname(info["script"]))
    return True


# ------------------------------------------------------------------
# Online hub: merge everyone's learning without installing Google Drive or sharing a folder
# local Zoe → push (shareable learning only) → hub → pull → other users' Zoe
# ------------------------------------------------------------------
HUB_FILES = ["profile.json", "examples.csv", "skills.json", "routines.json", "memory.jsonl"]
HUB_STATE_FILE = os.path.join(HUB_DIR, "state.json")
HUB_LIMIT = 4_500_000                                   # At most this many bytes of shared learning per person
HUB_STATE = {"info": None, "info_time": 0.0}
UPDATE_STATE = {"state": "", "version": "", "error": ""}


def hub_call(action, url=None, timeout=45, **fields):
    url = url or hub_url()
    if not url:
        raise RuntimeError(T("অনলাইন হাব যুক্ত নেই", "No online hub is connected"))
    body = json.dumps(dict(fields, action=action, app="Zoe", version=APP_VERSION), ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "text/plain;charset=utf-8",
                                                              "User-Agent": f"Zoe/{APP_VERSION}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:   # Google redirects first; urllib follows by itself
            raw = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        raise RuntimeError(T(f"হাব উত্তর দিচ্ছে না ({error.code})। ঠিকানা আর Deploy-এর 'Anyone' অনুমতি দেখুন।",
                             f"The hub is not answering ({error.code}). Check the address and the 'Anyone' access in Deploy."))
    except (urllib.error.URLError, TimeoutError, OSError):
        raise RuntimeError(T("ইন্টারনেট নেই বা হাবে পৌঁছানো যাচ্ছে না। পরে নিজে থেকেই আবার চেষ্টা করবো।",
                             "No internet or the hub can't be reached. I'll try again by myself later."))
    try:
        data = json.loads(raw)
    except ValueError:
        raise RuntimeError(T("হাব থেকে ঠিক উত্তর আসেনি। Web app URL-টা ঠিক আছে তো? (…/exec দিয়ে শেষ হয়)",
                             "The hub didn't answer properly. Is the Web app URL right? (it ends with …/exec)"))
    if not data.get("ok"):
        raise RuntimeError(data.get("error") or "hub error")
    return data


def hub_files_of(cid):
    """My shareable learning (made by export_shared), within the hub's limit."""
    mine = os.path.join(HUB_DIR, "contributors", cid)
    files = {}
    for filename in HUB_FILES:
        try:
            with open(os.path.join(mine, filename), encoding="utf-8") as f:
                files[filename] = f.read()
        except OSError:
            pass
    while sum(len(v.encode("utf-8")) for v in files.values()) > HUB_LIMIT and files.get("memory.jsonl"):
        lines = files["memory.jsonl"].splitlines(True)              # If too large, drop old memory
        files["memory.jsonl"] = "".join(lines[len(lines) // 4 + 1:])
    return files


def hub_sync():
    """Push new local learning (only if changed), pull others' new learning."""
    cid = contributor_id()
    export_shared()
    state = read_json(HUB_STATE_FILE, {})
    files = hub_files_of(cid)
    try:                                                            # Don't send again if only the time changed
        profile = {k: v for k, v in json.loads(files.get("profile.json", "{}")).items() if k != "updated"}
    except ValueError:
        profile = {}
    digest = hashlib.sha1(json.dumps([profile, {k: v for k, v in files.items() if k != "profile.json"}],
                                     sort_keys=True).encode("utf-8")).hexdigest()
    if files and state.get("pushed") != digest:
        hub_call("push", cid=cid, files=files)
        state["pushed"] = digest
        state["pushed_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    changed = 0
    for _ in range(10):                                            # Comes in several parts when there's a lot
        data = hub_call("pull", cid=cid, since=state.get("since", 0), epoch=state.get("epoch", 0))
        if data.get("epoch") and data["epoch"] != state.get("epoch"):
            # The owner deleted something or blocked someone: drop the old copy and fetch fresh from the hub
            others = os.path.join(HUB_DIR, "contributors")
            for folder in os.listdir(others) if os.path.isdir(others) else []:
                if folder != cid:
                    shutil.rmtree(os.path.join(others, folder), ignore_errors=True)
            state["epoch"] = data["epoch"]
            changed += 1
        for person in data.get("people", []):
            other = str(person.get("cid", ""))
            if not re.fullmatch(r"[a-f0-9]{6,32}", other) or other == cid:
                continue
            folder = os.path.join(HUB_DIR, "contributors", other)
            os.makedirs(folder, exist_ok=True)
            for filename, content in (person.get("files") or {}).items():
                if filename in HUB_FILES and isinstance(content, str):
                    with open(os.path.join(folder, filename), "w", encoding="utf-8", newline="") as f:
                        f.write(content)
            changed += 1
        state["since"] = data.get("now", state.get("since", 0))
        if not data.get("more"):
            break
    state["pulled_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    write_json(HUB_STATE_FILE, state)
    if changed:
        SHARED_CACHE.update(stamp=None, data=None)
    return changed


def hub_release(force=False):
    """Which installer is newest on the hub (checked every half hour)."""
    if not hub_url():
        return None
    if force or time.time() - HUB_STATE["info_time"] > 1800:
        try:
            HUB_STATE["info"] = hub_call("info", timeout=20)
        except Exception as error:
            SYNC_STATE["error"] = str(error)
        HUB_STATE["info_time"] = time.time()
    return HUB_STATE["info"]


def hub_connect(url):
    """Set the hub address from settings (for the hub's creator, or anyone given the address)."""
    url = (url or "").strip()
    if not re.match(r"^https://script\.google\.com/.+/exec$", url) and not url.startswith("http://127.0.0.1"):
        raise RuntimeError(T("ঠিকানাটা https://script.google.com/… দিয়ে শুরু আর /exec দিয়ে শেষ হওয়ার কথা।",
                             "The address should start with https://script.google.com/… and end with /exec."))
    hub_call("ping", url=url, timeout=30)
    update_settings({"hub_url": url, "hub_off": False})
    write_json(HUB_FILE, {"url": url})                 # The next build puts this address inside the installer
    contributor_id()
    SHARED_CACHE.update(stamp=None, data=None)
    SYNC_STATE["exported"] = ""
    os.makedirs(HUB_DIR, exist_ok=True)
    write_json(HUB_STATE_FILE, {})
    HUB_STATE["info_time"] = 0.0
    sync_shared_now()
    train()
    return url


def hub_leave():
    update_settings({"hub_off": True, "hub_url": ""})
    SHARED_CACHE.update(stamp=None, data=None)
    train()


# ------------------------------------------------------------------
# Hub owner's controls: see who shares what, delete, block, approve
# ------------------------------------------------------------------
HUB_ADMIN_FILE = os.path.join(LOCAL_HOME, "hub_admin.json")     # The owner's secret key: only on this PC


def hub_admin_key():
    saved = read_json(HUB_ADMIN_FILE, {})
    return saved.get("key") if saved.get("hub") == hub_url() else None


def hub_claim():
    key = secrets.token_urlsafe(32)
    hub_call("claim", admin=key, cid=contributor_id())
    write_json(HUB_ADMIN_FILE, {"hub": hub_url(), "key": key})
    HUB_STATE["info_time"] = 0.0
    return True


def hub_admin(action, **fields):
    key = hub_admin_key()
    if not key:
        raise RuntimeError(T("এই পিসি হাবের মালিক হিসেবে যুক্ত নয়।", "This PC isn't connected as the hub owner."))
    result = hub_call("admin_" + action, admin=key, **fields)
    if action in ("remove", "block", "approve", "reject"):         # Sync the local copy right away too
        threading.Thread(target=sync_shared_now, daemon=True).start()
    return result


def download_and_install(info):
    """Download and run the new Zoe-Setup; it closes this Zoe, installs the new one and reopens it."""
    UPDATE_STATE.update(state="downloading", version=info["version"], error="")
    try:
        target = os.path.join(tempfile.gettempdir(), f"Zoe-Setup-{info['version']}.exe")
        request = urllib.request.Request(info["download"], headers={"User-Agent": "Mozilla/5.0 Zoe"})
        with urllib.request.urlopen(request, timeout=60) as response, open(target + ".part", "wb") as f:
            first = response.read(65536)
            if not first.startswith(b"MZ"):
                raise RuntimeError(T("ডাউনলোড ঠিকমতো হয়নি (Google Drive ফাইলটা সবার জন্য খোলা আছে তো?)",
                                     "The download didn't work (is the Google Drive file shared with anyone who has the link?)"))
            f.write(first)
            shutil.copyfileobj(response, f, 1 << 20)
        os.replace(target + ".part", target)
        UPDATE_STATE["state"] = "installing"
        if os.name == "nt":
            subprocess.Popen([target, "--update"], close_fds=True)
        return target
    except Exception as error:
        UPDATE_STATE.update(state="failed", error=str(error))
        log_error()
        notify("system", ("আপডেট হয়নি", "Update failed"), (str(error), str(error)))
        return None


# ------------------------------------------------------------------
# Uninstall: from Windows' "Apps" list or Zoe.exe --uninstall
# ------------------------------------------------------------------
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Zoe"


def message_box(text, title="Zoe", flags=0):
    try:
        return ctypes.windll.user32.MessageBoxW(0, text, title, flags | 0x40000)   # Shown on top of everything
    except Exception:
        return 6


def uninstall_app():
    if message_box("Zoe আনইনস্টল করবেন?\n\nUninstall Zoe?", "Zoe", 0x24) != 6:
        return
    keep = message_box("আপনার চ্যাট, নোট আর Zoe-র শেখা রেখে দেবো?\n"
                       "(হ্যাঁ = রেখে দাও, আবার ইনস্টল করলে সব ফিরে পাবেন)\n\n"
                       "Keep your chats, notes and Zoe's learning?\n(Yes = keep them for a future install)",
                       "Zoe", 0x24) == 6
    creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(["taskkill", "/f", "/im", "Zoe.exe", "/fi", f"PID ne {os.getpid()}",
                    "/fi", f"USERNAME eq {os.environ.get('USERNAME', '')}"], creationflags=creation, capture_output=True)
    programs = os.path.join(os.environ.get("APPDATA", ""), "Microsoft", "Windows", "Start Menu", "Programs")
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders") as key:
            desktop = winreg.QueryValueEx(key, "Desktop")[0]
    except Exception:
        pass
    for link in (os.path.join(desktop, "Zoe.lnk"), os.path.join(programs, "Zoe.lnk"), STARTUP_LINK):
        try:
            os.remove(link)
        except OSError:
            pass
    try:
        import winreg
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY)
    except Exception:
        pass
    if not keep:
        shutil.rmtree(LOCAL_HOME, ignore_errors=True)    # Data moved to Google Drive isn't touched
    app_dir = os.path.dirname(sys.executable)
    if os.path.basename(app_dir).lower() == "zoe":       # Own folder: deleted after Zoe closes
        subprocess.Popen(f'cmd /c ping 127.0.0.1 -n 4 >nul & rmdir /s /q "{app_dir}"',
                         cwd=tempfile.gettempdir(), creationflags=creation, close_fds=True)
    message_box("Zoe আনইনস্টল হয়েছে।" + ("\nআপনার ডেটা রাখা আছে।" if keep else "") +
                "\n\nZoe has been uninstalled." + ("\nYour data was kept." if keep else ""), "Zoe", 0x40)


def make_my_shortcuts():
    """When another Windows user runs Zoe for the first time, create shortcuts on their desktop and Start menu."""
    marker = os.path.join(LOCAL_HOME, "shortcuts_done")
    if not FROZEN or os.name != "nt" or os.path.exists(marker):
        return
    script = ("$w = New-Object -ComObject WScript.Shell; "
              "foreach ($dir in @([Environment]::GetFolderPath('Desktop'), (Join-Path $env:APPDATA 'Microsoft\\Windows\\Start Menu\\Programs'))) { "
              "$s = $w.CreateShortcut((Join-Path $dir 'Zoe.lnk')); $s.TargetPath = $env:ZOE_TARGET; "
              "$s.WorkingDirectory = (Split-Path $env:ZOE_TARGET); $s.IconLocation = $env:ZOE_TARGET + ',0'; $s.Save() }")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", script], env=dict(os.environ, ZOE_TARGET=sys.executable),
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=30)
        with open(marker, "w") as f:
            f.write("ok")
    except Exception:
        log_error()


# ------------------------------------------------------------------
# Notifications and reminders (reminders survive closing the app)
# ------------------------------------------------------------------
def both(value):
    """Keep both languages in notifications, so they show correctly even after a language change."""
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return {"bn": value[0], "en": value[1]}
    return {"bn": value, "en": value}


def notify(kind, title, text=""):
    """Add a new item to the notification list (kind: reminder / learned / system).
    title and text can be (Bangla, English) pairs."""
    import uuid
    with FILE_LOCK:
        items = read_json(NOTIFICATIONS_FILE, [])
        items.append({"id": uuid.uuid4().hex[:10], "kind": kind, "title": both(title), "text": both(text),
                      "time": datetime.datetime.now().isoformat(timespec="seconds"), "read": False})
        write_json(NOTIFICATIONS_FILE, items[-200:])
    if kind in ("reminder", "colab") and phone_key():      # Reminders and Colab news go to the phone too
        pick = lambda v: v[0] if isinstance(v, (tuple, list)) else str(v or "")
        threading.Thread(target=phone_send, args=({"type": "notify", "title": pick(title), "text": pick(text)},),
                         daemon=True).start()


def add_reminder(seconds, note, message):
    import uuid
    due = datetime.datetime.now() + datetime.timedelta(seconds=seconds)
    item = {"id": uuid.uuid4().hex[:10], "due": due.isoformat(timespec="seconds"), "note": note,
            "message": message, "lang": getattr(LOCAL, "lang", "bn")}
    with FILE_LOCK:
        items = read_json(REMINDERS_FILE, [])
        items.append(item)
        write_json(REMINDERS_FILE, items)
    return item


def fire_reminder(item, late=False):
    LOCAL.lang = LAST_LANG[0]
    note = item.get("note", "")
    title = ("রিমাইন্ডার", "Reminder")
    message = [("⏰ সময় হয়েছে! " + note).strip(), ("⏰ Time's up! " + note).strip()]
    if late:
        message[0] += " (অ্যাপ বন্ধ থাকায় দেরিতে মনে করালাম)"
        message[1] += " (late, the app was closed)"
    notify("reminder", title, tuple(message))
    title, message = pick(title), pick(tuple(message))
    current = settings()
    if current["reminder_popup"] and not current["dnd"]:
        popup(message, f"{name()} · {title}", sound=current["reminder_sound"])


def reminder_loop():
    """Check every second whether a reminder is due."""
    first = True
    while True:
        try:
            now = datetime.datetime.now()
            with FILE_LOCK:
                items = read_json(REMINDERS_FILE, [])
                due = [i for i in items if datetime.datetime.fromisoformat(i["due"]) <= now]
                if due:
                    write_json(REMINDERS_FILE, [i for i in items if i not in due])
            for item in due:
                late = first and (now - datetime.datetime.fromisoformat(item["due"])).total_seconds() > 60
                fire_reminder(item, late)
        except Exception:
            log_error()
        first = False
        time.sleep(1)


def cancel_reminder(reminder_id):
    with FILE_LOCK:
        items = read_json(REMINDERS_FILE, [])
        left = [i for i in items if i["id"] != reminder_id]
        write_json(REMINDERS_FILE, left)
    return len(left) != len(items)


# ------------------------------------------------------------------
# Schedules: "every day at 9 am open Gmail", "every Friday at 10 pm remind me ..."
# ------------------------------------------------------------------
SCHEDULES_FILE = os.path.join(HERE, "schedules.json")
WEEKDAY_NAMES = [  # Monday = 0
    ("monday", "mon", "shombar", "sombar", "somobar", "সোমবার", "সোমবারে"),
    ("tuesday", "tue", "mongolbar", "mongalbar", "মঙ্গলবার", "মঙ্গলবারে"),
    ("wednesday", "wed", "budhbar", "budhobar", "বুধবার", "বুধবারে"),
    ("thursday", "thu", "brihospotibar", "brihoshpotibar", "bishudbar", "বৃহস্পতিবার", "বৃহস্পতিবারে"),
    ("friday", "fri", "shukrobar", "sukrobar", "jummabar", "শুক্রবার", "শুক্রবারে"),
    ("saturday", "sat", "shonibar", "sonibar", "শনিবার", "শনিবারে"),
    ("sunday", "sun", "robibar", "রবিবার", "রবিবারে"),
]
DAY_BN = ["সোম", "মঙ্গল", "বুধ", "বৃহস্পতি", "শুক্র", "শনি", "রবি"]
DAY_EN = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DAILY_RE = r"\b(?:protidin|protidine|prottekdin|prottek\s+din|roj|rojj|daily|every\s*day|each\s+day)\b|প্রতিদিন|প্রত্যেক\s*দিন|রোজ"
WORKDAY_RE = r"\b(?:weekdays?|every\s+weekday|workdays?|office\s+er\s+din|kormodibos\w*)\b|কর্মদিবস\w*|অফিসের\s+দিন"
EVERY_RE = r"\b(?:proti|prottek|every|each)\b|প্রতি|প্রত্যেক"
PERIODS = {  # Time-of-day words → how the hour changes
    "bhor": "early", "ভোর": "early", "sokal": "am", "shokal": "am", "সকাল": "am", "morning": "am",
    "dupur": "noon", "দুপুর": "noon", "noon": "noon", "afternoon": "pm", "bikel": "pm", "bikal": "pm", "বিকেল": "pm",
    "sondha": "pm", "shondha": "pm", "sondhay": "pm", "সন্ধ্যা": "pm", "evening": "pm",
    "rat": "night", "raat": "night", "রাত": "night", "night": "night", "tonight": "night",
}
TIME_RE = re.compile(
    r"(?:(?P<sare>sare|shade|সাড়ে)\s*)?(?P<h>\d{1,2})(?:\s*[:.]\s*(?P<m>\d{2}))?\s*"
    r"(?P<ampm>a\.?m\.?|p\.?m\.?)?\s*(?P<ta>tay|tae|ta|tar|টায়|টা|টার)?(?!\d)", re.I)


def find_clock(text):
    """Clock time from text (hour, minute, the part of the text where it was found)."""
    plain = text.translate(BN_DIGITS)
    for match in TIME_RE.finditer(plain):
        has_marker = match.group("m") or match.group("ampm") or match.group("ta")
        before = plain[max(0, match.start() - 12):match.start()].lower()
        if not has_marker and not re.search(r"\b(?:at|e)\s*$", before):
            continue
        hour, minute = int(match.group("h")), int(match.group("m") or 0)
        if hour > 24 or minute > 59:
            continue
        if match.group("sare"):
            minute = 30
        period = next((kind for word, kind in PERIODS.items() if re.search(rf"(?<![\w\u0980-\u09FF]){word}", plain.lower())), None)
        ampm = (match.group("ampm") or "").lower().replace(".", "")
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        elif not ampm:
            if period in ("pm", "night") and hour < 12 and not (period == "night" and hour <= 4):
                hour += 12
            elif period == "noon" and hour <= 5:
                hour += 12
            elif period == "night" and hour == 12:
                hour = 0
            elif period is None and 1 <= hour <= 6:
                hour += 12                               # "5 tay" usually means 5 pm
        return hour % 24, minute, match.span()
    return None


def schedule_days(text):
    lower = text.lower()
    if re.search(WORKDAY_RE, lower):
        return [6, 0, 1, 2, 3]                            # Bangladeshi office days: Sunday to Thursday
    named = [i for i, names in enumerate(WEEKDAY_NAMES)
             if any(re.search(rf"(?<![\w\u0980-\u09FF]){re.escape(n)}(?![a-z])", lower) for n in names)]
    if named and re.search(EVERY_RE, lower):
        return named
    if re.search(DAILY_RE, lower):
        return list(range(7))
    return None


SCHEDULE_WORDS = set("""protidin protidine prottekdin prottek roj rojj daily every each day proti weekday weekdays workday workdays
office er din at on e te ta tay tae and ar o in the morning evening night afternoon sokal shokal dupur bikel bikal sondha shondha
sondhay rat raat bhor noon tonight am pm a.m. p.m. sare shade kormodibose kormodibos প্রতিদিন প্রত্যেক দিন রোজ প্রতি সকাল দুপুর বিকেল
সন্ধ্যা রাত ভোর টায় টা এ তে আর ও সাড়ে কর্মদিবসে অফিসের""".split())


def describe_days(days):
    if len(days) == 7:
        return T("প্রতিদিন", "every day")
    if sorted(days) == [0, 1, 2, 3, 6]:
        return T("রবি থেকে বৃহস্পতিবার", "Sunday to Thursday")
    return T("প্রতি " + ", ".join(DAY_BN[d] + "বার" for d in sorted(days)), "every " + ", ".join(DAY_EN[d] for d in sorted(days)))


def clock_label(hour, minute):
    stamp = datetime.time(hour, minute)
    if getattr(LOCAL, "lang", "bn") == "en":
        return stamp.strftime("%I:%M %p").lstrip("0")
    part = "রাত" if hour < 4 or hour >= 20 else "ভোর" if hour < 6 else "সকাল" if hour < 12 else "দুপুর" if hour < 15 else "বিকেল" if hour < 18 else "সন্ধ্যা"
    return f"{part} {bn((hour % 12) or 12)}টা" + (f" {bn(minute)} মিনিটে" if minute else "য়")


DOMAIN_OPEN_RE = re.compile(r"(?:\b(?:open|go\s+to|visit|browse)\s+(?:\S+\s+)?[\w-]+\.(?:com|net|org|io|bd|edu|gov|ai|app|dev|me|tv)\b)|"
                            r"(?:\b[\w-]+\.(?:com|net|org|io|bd|edu|gov|ai|app|dev|me|tv)\b.*\b(?:kholo|khulo|open\s*koro|e\s+jao)\b)|"
                            r"(?:[\w-]+\.(?:com|net|org|io|bd|edu|gov|ai|app|dev|me|tv)\b.*(?:খোলো|যাও))", re.I)
RELATIVE_TIME_RE = re.compile(r"\d+\s*(?:minutes?|minit|mins?|মিনিট|ghonta|ghanta|hours?|ঘণ্টা|ঘন্টা|seconds?|secs?|সেকেন্ড)", re.I)


def is_reminder_text(text):
    return bool(re.search(r"mone\s*kori?y?e|mone\s*koraw?|remind|মনে\s*করি?য়ে|মনে\s*করা|জানিয়ে\s*দি", text.lower()))


def parse_schedule(text):
    """Details if it's a schedule, otherwise None. Both a time and a day must be present."""
    days = schedule_days(text)
    clock = find_clock(text)
    if days is None or clock is None:
        return None
    hour, minute, (start_at, end_at) = clock
    rest = (text[:start_at] + " " + text[end_at:]).lower()
    for names in WEEKDAY_NAMES:
        for n in names:
            rest = re.sub(rf"(?<![\w\u0980-\u09FF]){re.escape(n)}(?![a-z])", " ", rest)
    rest = re.sub(WORKDAY_RE + "|" + DAILY_RE, " ", rest)
    words = [w for w in rest.split() if w.strip(",.") not in SCHEDULE_WORDS]
    command = " ".join(words).strip(" ,.-")
    if not command:
        return {"error": T("কী করবো সেটা বলুন, যেমন: protidin sokal 9 tay gmail kholo", "Tell me what to do, e.g. every day at 9 am open gmail")}
    reminder = is_reminder_text(command)
    message = " ".join(w for w in command.split() if w not in REMINDER_WORDS).strip() if reminder else ""
    return {"days": sorted(days), "time": f"{hour:02d}:{minute:02d}", "kind": "remind" if reminder else "run",
            "command": command, "message": message}


def add_schedule(item):
    import uuid
    item = dict(item, id=uuid.uuid4().hex[:10], lang=getattr(LOCAL, "lang", "bn"), last_run="",
                created=datetime.datetime.now().isoformat(timespec="seconds"))
    with FILE_LOCK:
        items = read_json(SCHEDULES_FILE, [])
        items.append(item)
        write_json(SCHEDULES_FILE, items)
    return item


def schedule_reply(item):
    hour, minute = map(int, item["time"].split(":"))
    when = f"{describe_days(item['days'])} {clock_label(hour, minute)}"
    if item["kind"] == "remind":
        what = T(f"মনে করিয়ে দেবো: {item['message'] or 'সময় হয়েছে'}", f"I'll remind you: {item['message'] or 'it is time'}")
    else:
        what = T(f"করবো: {item['command']}", f"I'll do: {item['command']}")
    return T(f"✅ সময়সূচি রাখলাম। {when} {what}। সেটিংস → দক্ষতা ও রুটিন থেকে মুছতে পারবেন।",
             f"✅ Scheduled. {when.capitalize()} {what}. You can delete it in Settings → Skills & routines.")


def one_time_reminder(text):
    """"kal sokal 9 tay mone koriye dio ..." → a one-time reminder at a set time."""
    if not is_reminder_text(text) or re.search(r"\d+\s*(?:minute|minit|min|mins|মিনিট|ghonta|ghanta|hour|ঘণ্টা|ঘন্টা|second|sec|সেকেন্ড)",
                                                 text.translate(BN_DIGITS).lower()):
        return None
    clock = find_clock(text)
    if not clock:
        return None
    hour, minute, (start_at, end_at) = clock
    now = datetime.datetime.now()
    tomorrow = re.search(r"\b(?:kal|kalke|tomorrow)\b|আগামীকাল|কাল", text.lower())
    due = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if tomorrow:
        due += datetime.timedelta(days=1)
    elif due <= now:
        due += datetime.timedelta(days=1)                # If the time has passed, the next day
    rest = (text[:start_at] + " " + text[end_at:]).lower()
    rest = re.sub(r"\b(?:kal|kalke|tomorrow|aj|aaj|ajke|today)\b|আগামীকাল|কাল|আজ", " ", rest)
    note = " ".join(w for w in rest.split() if w not in REMINDER_WORDS and w.strip(",.") not in SCHEDULE_WORDS).strip()
    add_reminder((due - now).total_seconds(), note, (T("⏰ সময় হয়েছে! ", "⏰ Time's up! ") + note).strip())
    day = T("আগামীকাল" if due.date() > now.date() else "আজ", "tomorrow" if due.date() > now.date() else "today")
    return T(f"ঠিক আছে, {day} {clock_label(hour, minute)} মনে করিয়ে দেবো" + (f": {note}" if note else "") + "।",
             f"OK, I'll remind you {day} at {clock_label(hour, minute)}" + (f": {note}" if note else "") + ".")


def list_schedules_text():
    items = read_json(SCHEDULES_FILE, [])
    if not items:
        return T("কোনো সময়সূচি নেই। যেমন বলুন: protidin sokal 9 tay gmail kholo", "No schedules yet. Try: every day at 9 am open gmail")
    lines = []
    for item in items:
        hour, minute = map(int, item["time"].split(":"))
        lines.append(f"• {describe_days(item['days'])} {clock_label(hour, minute)}: {item['command']}")
    return T("আপনার সময়সূচি:\n", "Your schedules:\n") + "\n".join(lines)


def delete_schedule(schedule_id):
    with FILE_LOCK:
        items = read_json(SCHEDULES_FILE, [])
        left = [i for i in items if i["id"] != schedule_id]
        write_json(SCHEDULES_FILE, left)
    return len(left) != len(items)


def run_schedule(item):
    LOCAL.lang = item.get("lang", "bn")
    LOCAL.chat_id = None
    if item["kind"] == "remind":
        fire_reminder({"note": item.get("message") or item["command"]})
        return
    result = run_chain(item["command"])
    if result.get("confirm"):                            # Shutdown/restart: ask again at the time
        ask = message_box(T("সময়সূচি অনুযায়ী: ", "Scheduled: ") + result["confirm"]["question"], name(), 0x24)
        if ask != 6:
            notify("schedule", ("সময়সূচি", "Schedule"), (f"'{item['command']}' করিনি (আপনি না বলেছেন)।", f"Skipped '{item['command']}' (you said no)."))
            return
        result = run_chain(item["command"], confirmed=True)
    replies = " ".join(step.get("reply", "") for step in result.get("steps", [])).strip()
    notify("schedule", ("সময়সূচির কাজ", "Scheduled task"), (f"⏰ {item['command']}: {replies}", f"⏰ {item['command']}: {replies}"))


def schedule_loop():
    """Check every 15 seconds whether a schedule is due. Skip that day if over 10 minutes late."""
    while True:
        try:
            now = datetime.datetime.now()
            today = now.date().isoformat()
            due = []
            with FILE_LOCK:
                items = read_json(SCHEDULES_FILE, [])
                changed = False
                for item in items:
                    hour, minute = map(int, item["time"].split(":"))
                    at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
                    if now.weekday() in item["days"] and at <= now and item.get("last_run") != today:
                        item["last_run"] = today
                        changed = True
                        if (now - at).total_seconds() <= 600:
                            due.append(dict(item))
                if changed:
                    write_json(SCHEDULES_FILE, items)
            for item in due:
                threading.Thread(target=run_schedule, args=(item,), daemon=True).start()
        except Exception:
            log_error()
        time.sleep(15)


# ------------------------------------------------------------------
# "Hey Zoe": listen only for the name with Windows' offline speech recognition; nothing is recorded or sent anywhere
# ------------------------------------------------------------------
WAKE_STATE = {"count": 0, "status": "off", "error": "", "ui_seen": 0.0, "last": 0.0, "failed_at": 0.0}
WAKE_PROC = [None]
APP_URL = [""]
WAKE_SCRIPT = r"""
Add-Type -AssemblyName System.Speech
$info = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() | Where-Object { $_.Culture.Name -like 'en-*' } | Select-Object -First 1
if (-not $info) { [Console]::Out.WriteLine('NORECOGNIZER'); [Console]::Out.Flush(); exit }
$engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine($info)
$choices = New-Object System.Speech.Recognition.Choices
$choices.Add([string[]]@(__PHRASES__))
$builder = New-Object System.Speech.Recognition.GrammarBuilder($choices)
$builder.Culture = $info.Culture
$wake = New-Object System.Speech.Recognition.Grammar($builder)
$wake.Name = 'wake'
$engine.LoadGrammar($wake)
$engine.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))   # অন্য কথা এদিকে যায়, তাই ভুল করে জাগে কম
try { $engine.SetInputToDefaultAudioDevice() } catch { [Console]::Out.WriteLine('NOMIC'); [Console]::Out.Flush(); exit }
[Console]::Out.WriteLine('READY'); [Console]::Out.Flush()
while ($true) {
  $heard = $engine.Recognize([TimeSpan]::FromSeconds(20))
  if ($heard -and $heard.Grammar.Name -eq 'wake' -and $heard.Confidence -ge __LIMIT__) {
    [Console]::Out.WriteLine('WAKE'); [Console]::Out.Flush()
  }
}
"""


def wake_phrases():
    who = re.sub(r"[^a-z ]", "", name().lower()).strip() or "zoe"
    return [f"hey {who}", f"hi {who}", f"okay {who}", f"ok {who}"]


def on_wake():
    now = time.time()
    if now - WAKE_STATE["last"] < 4:                       # After one call, ignore for a few seconds
        return
    WAKE_STATE["last"] = now
    WAKE_STATE["count"] += 1
    if now - WAKE_STATE["ui_seen"] > 6:                    # Window closed: open it and ask to listen right away
        if APP_URL[0]:
            open_window(APP_URL[0], listen=True)
        return
    try:                                                   # Window open: bring it forward; the page turns the mic on by itself
        hwnd = ctypes.windll.user32.FindWindowW(None, name())
        if hwnd:
            bring_forward(hwnd)
    except Exception:
        pass


def read_wake(process):
    for raw in process.stdout:
        line = raw.decode("utf-8", "replace").strip()
        if line == "READY":
            WAKE_STATE.update(status="listening", error="")
        elif line == "WAKE":
            on_wake()
        elif line == "NORECOGNIZER":
            WAKE_STATE.update(status="error", error=T(
                "এই Windows-এ ইংরেজি কণ্ঠ-চেনা (speech recognition) নেই। Settings → Time & language → Speech থেকে English যোগ করুন।",
                "This Windows has no English speech recognizer. Add English in Settings → Time & language → Speech."))
        elif line == "NOMIC":
            WAKE_STATE.update(status="error", error=T("কোনো মাইক্রোফোন পাওয়া যায়নি।", "No microphone was found."))
    if WAKE_STATE["status"] == "listening":
        WAKE_STATE["status"] = "restarting"
    WAKE_STATE["failed_at"] = time.time()


def stop_wake():
    process = WAKE_PROC[0]
    if process and process.poll() is None:
        process.kill()
    WAKE_PROC[0] = None


def wake_loop():
    """Keep the small name-listening program running while it's on in settings; stop it when turned off."""
    while True:
        try:
            wanted = os.name == "nt" and setting("wake_word")
            process = WAKE_PROC[0]
            running = process is not None and process.poll() is None
            if not wanted:
                if running:
                    stop_wake()
                WAKE_STATE.update(status="off", error="")
            elif not running and time.time() - WAKE_STATE["failed_at"] > (300 if WAKE_STATE["status"] == "error" else 15):
                script = WAKE_SCRIPT.replace("__PHRASES__", ",".join(f"'{p}'" for p in wake_phrases())) \
                                    .replace("__LIMIT__", "0.80")
                WAKE_STATE["status"] = "starting"
                process = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
                                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                                           creationflags=NO_WINDOW)
                WAKE_PROC[0] = process
                threading.Thread(target=read_wake, args=(process,), daemon=True).start()
        except Exception:
            log_error()
            WAKE_STATE["failed_at"] = time.time()
        time.sleep(2)


# ------------------------------------------------------------------
# Self-check: every problem in one place
# ------------------------------------------------------------------
def self_check():
    """Check every part: (name, ok: True/False/None=warning, details, what to do)."""
    results = {}

    def check(key, work):
        try:
            results[key] = work()
        except Exception as error:
            results[key] = (False, str(error)[:200], "")

    def internet():
        try:
            urllib.request.urlopen("https://www.google.com/generate_204", timeout=6)
            return True, T("ইন্টারনেট আছে", "Online"), ""
        except Exception:
            return False, T("ইন্টারনেট নেই", "No internet"), T("Wi-Fi বা নেট সংযোগ দেখুন। ইন্টারনেট ছাড়াও কমান্ড আর শেখা জিনিস চলবে।",
                                                              "Check Wi-Fi or your connection. Commands and learned things still work offline.")

    def gemini():
        if not gemini_key():
            return None, T("key দেওয়া নেই (ঐচ্ছিক)", "No key (optional)"), T("যেকোনো প্রশ্নের উত্তর আর ছবির জন্য সেটিংস → Zoe ও Gemini-তে key দিন।",
                                                                        "Add a key in Settings → Zoe & Gemini for any question and pictures.")
        if not setting("gemini_enabled"):
            return None, T("সেটিংসে বন্ধ রাখা", "Turned off in Settings"), ""
        call_gemini("Reply with just: OK")
        return True, T(f"কাজ করছে ({GEMINI_STATUS.get('model', '')})", f"Working ({GEMINI_STATUS.get('model', '')})"), ""

    def hub():
        if not hub_url():
            return None, T("অনলাইন হাবে যুক্ত নেই", "Not connected to the online hub"), T("সেটিংস → শেয়ার করা শেখা থেকে যুক্ত হতে পারেন।", "You can connect in Settings → Shared learning.")
        hub_call("ping", timeout=20)
        state = read_json(HUB_STATE_FILE, {})
        return True, T(f"যুক্ত আছে · শেষ মিলিয়েছে {state.get('pulled_at', '—')}", f"Connected · last sync {state.get('pulled_at', '—')}"), ""

    def data():
        probe = os.path.join(HERE, ".zoe_write_test")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        free = shutil.disk_usage(HERE).free / 1024 ** 3
        detail = T(f"{HERE} · খালি জায়গা {free:.1f} GB", f"{HERE} · {free:.1f} GB free")
        if free < 1:
            return None, detail, T("ড্রাইভে জায়গা কম, কিছু ফাইল সরান।", "The drive is nearly full; free some space.")
        return True, detail, ""

    def learning():
        rows = read_examples()
        if model is None:
            return False, T("মডেল তৈরি হয়নি", "The model isn't built"), T("Zoe বন্ধ করে আবার খুলুন।", "Close and reopen Zoe.")
        return True, T(f"{bn(len(rows))}টা উদাহরণ থেকে শিখেছে, {bn(len({i for _, i in rows}))} ধরনের কাজ",
                       f"Learned from {len(rows)} examples, {len({i for _, i in rows})} kinds of task"), ""

    def wake():
        if os.name != "nt":
            return None, T("শুধু Windows-এ", "Windows only"), ""
        if not setting("wake_word"):
            return None, T("বন্ধ (সেটিংস → সাধারণ থেকে চালু করুন)", "Off (turn on in Settings → General)"), ""
        if WAKE_STATE["status"] == "listening":
            return True, T("শুনছে", "Listening"), ""
        return False, WAKE_STATE["error"] or T("চালু হচ্ছে বা থেমে আছে", "Starting or stopped"), WAKE_STATE["error"] and "" or T("এক মিনিট পর আবার দেখুন।", "Check again in a minute.")

    def version():
        info = update_info()
        if info:
            return None, T(f"নতুন ভার্সন {info['version']} এসেছে", f"Version {info['version']} is available"), T("সেটিংস → পরিচিতি থেকে আপডেট করুন।", "Update in Settings → About.")
        return True, T(f"{APP_VERSION} (সবশেষ)", f"{APP_VERSION} (latest)"), ""

    checks = [("internet", internet), ("gemini", gemini), ("hub", hub), ("data", data), ("learning", learning),
              ("wake", wake), ("version", version)]
    workers = [threading.Thread(target=check, args=item) for item in checks]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(45)
    names = {"internet": T("ইন্টারনেট", "Internet"), "gemini": "Gemini", "hub": T("অনলাইন হাব", "Online hub"),
             "data": T("ডেটা ফোল্ডার", "Data folder"), "learning": T("নিজের মডেল", "Own model"),
             "wake": T("\"Hey Zoe\"", "\"Hey Zoe\""), "version": T("ভার্সন", "Version")}
    out = []
    for key, _ in checks:
        ok, detail, fix = results.get(key, (False, T("সময়মতো উত্তর আসেনি", "Timed out"), ""))
        out.append({"key": key, "name": names[key], "ok": ok, "detail": detail, "fix": fix})
    return out


def self_check_text():
    lines = []
    for item in self_check():
        mark = "✅" if item["ok"] else ("⚠️" if item["ok"] is None else "❌")
        lines.append(f"{mark} {item['name']}: {item['detail']}" + (f"\n    → {item['fix']}" if item["fix"] and item["ok"] is not True else ""))
    return T("নিজেকে পরীক্ষা করলাম:\n", "Self-check:\n") + "\n".join(lines)


# ------------------------------------------------------------------
# What's new (shown once after an update)
# ------------------------------------------------------------------
CHANGELOG = {
    "1.8.2": (["Colab খোলার পরের কথা (\"now open ML_LAB and run it, after that Lab project\") Colab-এর কাজ বলেই বোঝে, একই অ্যাকাউন্টে",
               "নোটবুকের নাম থেকে \"now\", \"it\" জাতীয় বাড়তি শব্দ বাদ যায়",
               "কোনো অ্যাকাউন্টে প্রথমবার চালালে সাইন-ইনের কথা আগেই জানায়"],
              ["After opening Colab, follow-ups (\"now open ML_LAB and run it, after that Lab project\") are understood as Colab jobs on the same account",
               "Words like \"now\" and \"it\" no longer end up in notebook names",
               "Says up front when an account needs a one-time sign-in"]),
    "1.8.1": (["স্ক্রিন রেকর্ড: \"screen record shuru koro\" — Snipping Tool দিয়ে পুরো স্ক্রিন রেকর্ড; \"screen record bondho koro\" দিয়ে থামে"],
              ["Screen recording: \"start screen recording\" records the whole screen with Snipping Tool; \"stop screen recording\" stops it"]),
    "1.8.0": (["আরও অনেক ট্রেনিং: ২০০+ রকমের বাস্তব কমান্ড (বানান ভুল, Banglish, লম্বা বাক্য) দিয়ে পরীক্ষা করে শেখানো",
               "\"sound kom koro\", \"volume off koro\", \"chrome ta kete dao\", \"net bondho koro\", \"cv kothay\" ইত্যাদি এখন ঠিক বোঝে",
               "\"what is …\" জাতীয় প্রশ্ন আর \"khuje dekho …\" সার্চ আলাদা করে চেনে",
               "\"windows update settings kholo\", \"new excel sheet kholo\", \"vocabulary file ta kholo\" ঠিক করা"],
              ["Much more training: tested and taught with 200+ real-world commands (typos, Banglish, long sentences)",
               "Now understands \"sound kom koro\", \"volume off koro\", \"chrome ta kete dao\", \"net bondho koro\", \"where is my cv\" and more",
               "Tells questions (\"what is …\") apart from web searches (\"khuje dekho …\")",
               "Fixed \"windows update settings\", \"new excel sheet\", \"vocabulary file ta kholo\""]),
    "1.7.1": (["Notepad/Word খোলা থাকলে \"open vocabulary\" বা \"vocabulary ta kholo\" বললে সেই ফাইলটা খোলে — সামনে কোন অ্যাপ আছে Zoe নিজেই দেখে নেয়",
               "অ্যাপ বা সাইটের নাম না হলে ঐ নামের ফাইল খুঁজে খোলে"],
              ["With Notepad/Word open, \"open vocabulary\" opens that file — Zoe checks which app is in front",
               "If a name isn't an app or a site, Zoe looks for a file with that name and opens it"]),
    "1.7.0": (["ফাইল খোলা: \"open vocabulary on word\" — ফাইল খুঁজে সরাসরি Word-এ খোলে (বানান ভুল হলেও)",
               "\"open word and take a blank document\" — সরাসরি নতুন ফাঁকা ডকুমেন্ট; Excel/PowerPoint-এও",
               "অ্যাপ খোলার পরের কথা সেই অ্যাপের ভেতরের কাজ হিসেবে বোঝে, আর পপআপ এলে নিজেই সামলায়",
               "Windows সেটিংসের যেকোনো পাতা: \"open settings and go to apps\", \"settings e display\"",
               "ক্যামেরায় ছবি তোলা আর ভিডিও শুরু/বন্ধ: \"chobi tolo\", \"video shuru koro\"",
               "স্ক্রিন দেখে কাজ আর মেসেজের আগে মিলিয়ে দেখা এখন অ্যান্টিভাইরাসে আটকায় না",
               "Colab: \"open colab on md shawon\" — প্রোফাইলের নাম দিয়ে অ্যাকাউন্ট চেনে"],
              ["Open files: \"open vocabulary on word\" finds the file and opens it in Word (even with typos)",
               "\"open word and take a blank document\" opens a new blank document directly; Excel/PowerPoint too",
               "What you say after opening an app is understood as a task inside that app, and pop-ups are handled",
               "Any Windows Settings page: \"open settings and go to apps\"",
               "Camera photos and video start/stop: \"take a photo\", \"start a video\"",
               "Screen actions and the check before sending messages no longer get blocked by antivirus",
               "Colab: \"open colab on md shawon\" recognizes the account by its profile name"]),
    "1.6.2": (["\"play X\" এখন YouTube-এ প্রথম ভিডিওটা সরাসরি চালায়, শুধু খুঁজে রাখে না (\"search\" বললে তবেই তালিকা)",
               "\"open yt and play X\" — YouTube দুবার খোলে না"],
              ["\"play X\" now plays the top YouTube video directly instead of just searching (say \"search\" for the list)",
               "\"open yt and play X\" no longer opens YouTube twice"]),
    "1.6.1": (["পিসির WhatsApp থেকে কল: \"lord ke call dao\", \"das ke video call dao\" — চ্যাট খুলে নিজেই কল বাটন চাপে",
               "স্ক্রিন দেখে কাজ (\"At line:1 char:1\" ত্রুটি) ঠিক করা হলো — ঠিক চ্যাট কিনা মিলিয়ে দেখাও এখন কাজ করে",
               "পিসিতে \"phone e das ke call dao\" বললে ফোনের Zoe-তে কলের বাটন চলে যায়"],
              ["Call from WhatsApp on the PC: \"call lord\", \"video call das\" — opens the chat and presses call",
               "Fixed screen actions (the \"At line:1 char:1\" error) — checking the right chat now works too",
               "Saying \"on my phone call das\" on the PC sends a call button to Zoe on the phone"]),
    "1.6.0": (["📱 ফোনে Zoe: যেকোনো জায়গা থেকে ফোনে বললেই পিসির Zoe করে দেয় (সেটিংস → 📱 ফোন)",
               "ফোনে কল আর WhatsApp: \"das ke call dao\", \"phone e rahim ke message dao: ami asbo\"",
               "রিমাইন্ডার আর Colab শেষ হওয়ার খবর ফোনেও আসে; ফোনের কথা পিসিতে \"📱 ফোন\" চ্যাটে জমা থাকে",
               "ফোন আর পিসির কথা তালাবন্ধ (এনক্রিপ্ট) থাকে, হাবও পড়তে পারে না",
               "নম্বর শেখানো: \"mone rekho das er phone 01XXXXXXXXX\""],
              ["📱 Zoe on your phone: say it on the phone from anywhere and this PC does it (Settings → 📱 Phone)",
               "Calls and WhatsApp on the phone: \"call das\", \"on my phone message rahim: coming\"",
               "Reminders and finished Colab jobs also reach the phone; phone talk is kept on the PC in a \"📱 Phone\" chat",
               "Phone ↔ PC messages are encrypted; not even the hub can read them",
               "Teach numbers: \"remember das's phone 01XXXXXXXXX\""]),
    "1.5.2": (["কোন সাইট কোন ব্রাউজারে খুলবে শিখে রাখে: একবার \"edge e yt kholo\" বললে পরের বার থেকে YouTube নিজেই Edge-এ খোলে",
               "\"sobkichu chrome e, yt edge e sobsomoy\" — একবারে বলে দিলেই মনে রাখে (Gmail প্রোফাইলও)",
               "\"yt khulo\" এখন শুধু YouTube খোলে, নিজে থেকে গান চালায় না",
               "উত্তরের জায়গায় অদ্ভুত কোড (\\u09ac…) দেখানোর বাগ ঠিক করা"],
              ["Remembers which browser each site opens in: say \"open yt in edge\" once and YouTube opens in Edge from then on",
               "\"everything in chrome, youtube always in edge\" — say it once and it's remembered (Gmail profile too)",
               "\"open yt\" now just opens YouTube instead of playing something",
               "Fixed replies sometimes showing raw code (\\u09ac…)"]),
    "1.5.1": (["নম্বর জানা থাকলেও WhatsApp চ্যাট এখন ডেস্কটপ অ্যাপে খোলে, Chrome-এ নয় (অ্যাপ না থাকলে তবেই WhatsApp Web)",
               "\"koro\", \"app e kholo\" জাতীয় পাল্টা কথায় Gemini এখন সত্যিই কাজটা করে, শুধু \"করে দিচ্ছি\" বলে থেমে থাকে না",
               "আগের কথার উপর নির্ভর করা ছোট বাক্য (\"koro\") ভুল করে শিখে রাখে না"],
              ["WhatsApp chats open in the desktop app even when the number is known, not in Chrome (WhatsApp Web only if the app isn't installed)",
               "Follow-ups like \"do it\" now really run the task instead of just saying \"I'm doing it\"",
               "Short follow-ups that depend on the conversation (\"do it\") are not learned by mistake"]),
    "1.5.0": (["পিসিতে ইনস্টল করা যেকোনো অ্যাপ নাম বললেই খোলে/বন্ধ করে: WhatsApp, Word, VS Code, Telegram, Spotify…",
               "নম্বর না জানলেও নাম দিয়ে WhatsApp চ্যাট খোলে: \"open conversation of ece lord\"; ঠিক চ্যাট কিনা স্ক্রিন দেখে মিলিয়ে তবেই মেসেজ পাঠায়",
               "\"do: …\" বা জটিল কাজে Gemini স্ক্রিন দেখে নিজে ক্লিক/টাইপ করে; \"থামো\" বললে থামে",
               "ইন্টারনেট থাকলে নিশ্চিত না হলে Gemini-কে দিয়ে মিলিয়ে নেয়; Gemini যেভাবে বোঝায় সেটা মনে রেখে অফলাইনেও সেভাবেই করে",
               "\"X kholo ar Y koro\", \"open X and open Y\" — দুটো কাজ আলাদা করে বোঝে",
               "যে কাজ ঠিকমতো হয়নি সেটা আর \"শেখা\" হয় না; ভাঙা শেখা দক্ষতাও এখন ঠিক চলে",
               "হাজারো নতুন উদাহরণে ট্রেনিং: বাংলা, Banglish, English-এ নানা ধাঁচে বলা কথা ভালো বোঝে"],
              ["Opens/closes any installed app by name: WhatsApp, Word, VS Code, Telegram, Spotify…",
               "Opens a WhatsApp chat by name even without the number (\"open conversation of ece lord\"); checks the screen before sending",
               "\"do: …\" or tricky tasks: Gemini looks at the screen and clicks/types by itself; say \"stop\" to stop",
               "When online and unsure, double-checks with Gemini, and remembers how Gemini understood it for offline use",
               "Understands two commands joined by \"and\" / \"ar\"",
               "Tasks that failed are never learned; old broken skills now work",
               "Trained on thousands of new examples in Bangla, Banglish and English"]),
    "1.4.0": (["Colab: \"colab e train notebook gpu diye run koro tarpor eval notebook\" — একটার পর একটা নিজে চালায়, শেষ হলে 🔔-তে জানায়",
               "আলাদা অ্যাকাউন্টের (ইমেইল বললে) নোটবুক একসাথে চলে; GPU/CPU/TPU বাছে, Drive mount-এর অনুমতিও দেয়",
               "পাতায় বাটন না পেলে Gemini দেখে বলে দেয় কোথায় ক্লিক, Zoe শিখে রাখে",
               "\"run the cell\" / \"run all cells\": খোলা Colab-এ সেল চালায়",
               "দুটো কাজ একসাথে ফাইল লিখলে তথ্য হারানোর লুকানো বাগ ঠিক করা"],
              ["Colab: \"run train notebook on colab with gpu then eval notebook\" runs them one after another and tells you in 🔔",
               "Notebooks on different accounts (mention the email) run at the same time; picks GPU/CPU/TPU and allows Drive mount",
               "If a button can't be found, Gemini looks at the page and shows where to click; Zoe remembers it",
               "\"run the cell\" / \"run all cells\" in an open Colab",
               "Fixed a hidden bug that could lose data when two tasks saved at once"]),
    "1.3.3": (["\"chrome e\", \"in edge\" বললে সেই ব্রাউজারে খোলে; সেটিংস → সাধারণ থেকে পছন্দের ব্রাউজার আর Gmail প্রোফাইল বেছে রাখা যায়",
               "ইমেইল বললে Chrome-এর সেই প্রোফাইলে খোলে; শুধু \"on chrome\" বললে এইমাত্র খোলা সাইটটা Chrome-এ খোলে",
               "Instagram, LinkedIn, X, Reddit, ChatGPT, Netflix, Drive, Maps, Daraz সহ আরও অনেক সাইট চেনে"],
              ["Say \"on chrome\" or \"in edge\" to pick the browser; choose your browser and Gmail profile in Settings → General",
               "Mention an email to use that Chrome profile; just \"on chrome\" reopens the last site in Chrome",
               "Knows many more sites: Instagram, LinkedIn, X, Reddit, ChatGPT, Netflix, Drive, Maps, Daraz…"]),
    "1.3.2": (["নাম বললে চ্যাট খোলা আর মেসেজ পাঠানো: \"Shin er chat kholo\", \"Shin ke message dao: hi\" (আগে একবার: \"mone rekho Shin er instagram …\")",
               "Zoe যে কাজ জানে না, Gemini ধাপে ধাপে শিখিয়ে দেয়; Zoe সেটা দক্ষতা হিসেবে শিখে রাখে",
               "যে বাক্য একবার শিখেছে, হুবহু সেটা বললে সবসময় সেই কাজটাই করে"],
              ["Open chats and message people by name: \"open Shin's chat\", \"message Shin: hi\" (once: \"remember Shin's instagram …\")",
               "Gemini teaches Zoe new tasks step by step, and Zoe keeps them as skills",
               "A sentence Zoe has learned always does exactly that task"]),
    "1.3.1": (["মেসেজ লিখে পাঠানো: \"write hi then send it\", \"likhe pathiye dao …\", \"send koro\" / \"পাঠিয়ে দাও\"",
               "\"write / likho / লেখো\" বললেও টাইপ করে, শুধু আসল লেখাটা",
               "Zoe-র ফোল্ডার Drive-এ অন্য জায়গায় সরালেও নিজে খুঁজে নেয়"],
              ["Write and send messages: \"write hi then send it\", \"send it\"",
               "\"write\" works like \"type\" and types only your words",
               "Finds its folder by itself if you move it inside Google Drive"]),
    "1.3.0": (["\"Hey Zoe\" বললে শোনে (সেটিংস → সাধারণ থেকে চালু করুন)",
               "সময় ধরে নিজে কাজ: \"protidin sokal 9 tay gmail kholo\", \"প্রতি শুক্রবার রাত ১০টায় মনে করিয়ে দিও …\"",
               "নির্দিষ্ট সময়ে রিমাইন্ডার: \"kal sokal 9 tay mone koriye dio …\"",
               "পিসির নতুন কাজ: গান থামানো/পরেরটা, উজ্জ্বলতা, Wi-Fi/Bluetooth, ফাইল খোঁজা, টাইপ করা, উইন্ডো সাজানো, কপি করা লেখা পড়া বা অনুবাদ",
               "আপনাকে মনে রাখে: \"mone rekho amar …\" (শুধু আপনার, কখনো শেয়ার হয় না)",
               "হাবের মালিক কে কী শেয়ার করছে দেখতে, মুছতে, ব্লক আর অনুমোদন দিতে পারেন",
               "সেটিংস → পরিচিতি → \"সব ঠিক আছে কি না দেখুন\"; আর পাশের তালিকায় পুরনো চ্যাট খোঁজা"],
              ["Listens for \"Hey Zoe\" (turn on in Settings → General)",
               "Scheduled tasks: \"every day at 9 am open gmail\", \"every friday at 10 pm remind me …\"",
               "Reminders at a set time: \"remind me tomorrow at 9 am …\"",
               "New PC actions: pause/next track, brightness, Wi-Fi/Bluetooth, find files, type text, arrange windows, read or translate copied text",
               "Remembers you: \"remember that my …\" (yours only, never shared)",
               "The hub owner can see what people share, remove things, block and approve",
               "Settings → About → \"Check everything\"; and search old chats in the side list"]),
    "1.2.1": (["অ্যাপ বা সাইট বন্ধ করা: \"close yt\", \"নোটপ্যাড বন্ধ করো\""], ["Close apps and sites: \"close yt\", \"close notepad\""]),
}


def whats_new():
    seen = setting("seen_version")
    if not seen:                                       # Fresh install: show nothing, just remember
        update_settings({"seen_version": APP_VERSION})
        return None
    if seen == APP_VERSION:
        return None
    items = []
    for version, (bn_items, en_items) in CHANGELOG.items():
        if version_tuple(seen) < version_tuple(version) <= version_tuple(APP_VERSION):
            items += T(bn_items, en_items)
    return {"version": APP_VERSION, "items": items} if items else None


# ------------------------------------------------------------------
# Searching old chats
# ------------------------------------------------------------------
def search_chats(query, limit=30):
    query = query.strip().lower()
    if not query:
        return []
    found = []
    for summary in list_chats():
        chat = load_chat(summary["id"]) or {}
        snippet = ""
        if query in summary.get("title", "").lower():
            snippet = summary["title"]
        for message in chat.get("messages", []):
            text = message.get("text") or ""
            index = text.lower().find(query)
            if index >= 0:
                start_at = max(0, index - 40)
                snippet = ("…" if start_at else "") + text[start_at:index + len(query) + 60].replace("\n", " ")
                break
        if snippet:
            found.append(dict(summary, snippet=snippet))
        if len(found) >= limit:
            break
    return found


# ------------------------------------------------------------------
# Zoe's own browser window (separate per Google account) — readable and controllable from inside
# Open Chrome with "remote debugging": find buttons, click, press keys, take screenshots, handle pop-ups
# (Chrome 136+ blocks debugging the default profile, hence a separate Zoe profile; needs one sign-in)
# ------------------------------------------------------------------
import base64 as _b64
import socket as _socket
import struct as _struct

ZOE_BROWSER_HOME = os.path.join(LOCAL_HOME, "browser")              # On this PC (not Drive): profiles get very large
ZOE_BROWSER_FILE = os.path.join(LOCAL_HOME, "browser_accounts.json")
BROWSER_LOCK = threading.RLock()


class WebSocket:
    """A tiny WebSocket client (only what's needed): send and read text."""

    def __init__(self, url, timeout=30):
        match = re.match(r"ws://([^/:]+):(\d+)(/.*)", url)
        if not match:
            raise RuntimeError("bad websocket url")
        host, port, path = match.group(1), int(match.group(2)), match.group(3)
        self.sock = _socket.create_connection((host, port), timeout=timeout)
        key = _b64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                           f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(1024)
            if not chunk:
                raise RuntimeError("websocket closed")
            head += chunk
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise RuntimeError("websocket refused")
        self.buffer = head.split(b"\r\n\r\n", 1)[1]
        self.lock = threading.Lock()

    def _read(self, size):
        while len(self.buffer) < size:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("websocket closed")
            self.buffer += chunk
        data, self.buffer = self.buffer[:size], self.buffer[size:]
        return data

    def send(self, text):
        payload = text.encode("utf-8")
        header = bytearray([0x81])
        size = len(payload)
        if size < 126:
            header.append(0x80 | size)
        elif size < 65536:
            header += bytes([0x80 | 126]) + _struct.pack(">H", size)
        else:
            header += bytes([0x80 | 127]) + _struct.pack(">Q", size)
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        with self.lock:
            self.sock.sendall(bytes(header) + mask + masked)

    def recv(self):
        message = b""
        while True:
            first, second = self._read(2)
            opcode, size = first & 0x0F, second & 0x7F
            if size == 126:
                size = _struct.unpack(">H", self._read(2))[0]
            elif size == 127:
                size = _struct.unpack(">Q", self._read(8))[0]
            if second & 0x80:
                mask = self._read(4)
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(self._read(size)))
            else:
                data = self._read(size)
            if opcode == 0x8:
                raise RuntimeError("websocket closed")
            if opcode == 0x9:                                  # ping → pong
                continue
            if opcode in (0x0, 0x1, 0x2):
                message += data
                if first & 0x80:
                    return message.decode("utf-8", "replace")

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


class Page:
    """One browser tab/pop-up: read, click, press keys, screenshot."""

    def __init__(self, target):
        self.target = target
        self.id = target["id"]
        self.ws = WebSocket(target["webSocketDebuggerUrl"])
        self.next = 0

    def call(self, method, timeout=30, **params):
        self.next += 1
        my_id = self.next
        self.ws.send(json.dumps({"id": my_id, "method": method, "params": params}))
        self.ws.sock.settimeout(timeout)
        while True:
            reply = json.loads(self.ws.recv())
            if reply.get("id") == my_id:
                if "error" in reply:
                    raise RuntimeError(reply["error"].get("message", "cdp error"))
                return reply.get("result", {})

    def eval(self, js, timeout=30):
        result = self.call("Runtime.evaluate", timeout=timeout, expression=js, returnByValue=True, awaitPromise=True)
        if result.get("exceptionDetails"):
            raise RuntimeError(str(result["exceptionDetails"].get("text", "js error")))
        return (result.get("result") or {}).get("value")

    def url(self):
        return self.eval("location.href") or ""

    def front(self):
        try:
            self.call("Page.bringToFront")
        except Exception:
            pass

    def key(self, combo):
        """e.g. "ctrl+f9", "enter", "escape"."""
        parts = combo.lower().split("+")
        mods = {"alt": 1, "ctrl": 2, "control": 2, "meta": 4, "shift": 8}
        flag = sum(mods[p] for p in parts if p in mods)
        name = next((p for p in parts if p not in mods), "")
        codes = {"enter": ("Enter", 13), "escape": ("Escape", 27), "esc": ("Escape", 27), "tab": ("Tab", 9),
                 "space": (" ", 32), "f9": ("F9", 120), "f10": ("F10", 121), "f5": ("F5", 116)}
        if name in codes:
            key_name, code = codes[name]
        else:
            key_name, code = name, ord(name.upper()[0]) if name else 0
        for kind in ("rawKeyDown", "keyUp"):
            self.call("Input.dispatchKeyEvent", type=kind, modifiers=flag, key=key_name, code=key_name,
                      windowsVirtualKeyCode=code, nativeVirtualKeyCode=code)

    def click_at(self, x, y):
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)

    def elements(self):
        """Every visible clickable thing (inside shadow DOM too): [{i, text, tag, role, x, y, checked}]."""
        return self.eval(ELEMENTS_JS) or []

    def text(self):
        return self.eval(TEXT_JS) or ""

    def click_text(self, choices, exact=False, roles=None):
        """Find a button/menu by its text and click it. Returns that text if found."""
        items = self.elements()
        for want in choices:
            low = want.lower()
            for el in items:
                text = (el.get("text") or "").lower()
                if roles and el.get("role") not in roles and el.get("tag") not in roles:
                    continue
                if (text == low) if exact else (text == low or (low in text and len(text) <= len(low) + 40)):
                    self.click_at(el["x"], el["y"])
                    return el["text"]
        return None

    def screenshot(self):
        data = self.call("Page.captureScreenshot", format="jpeg", quality=60).get("data", "")
        return "data:image/jpeg;base64," + data

    def close(self):
        self.ws.close()


ELEMENTS_JS = r"""(() => {
  const out = []; let n = 0;
  const CLICKY = ['button','a','input','select','label','md-radio','mwc-radio','paper-radio-button','md-text-button','md-filled-button',
    'md-outlined-button','mwc-button','paper-button','colab-run-button','md-checkbox','mwc-checkbox','paper-item','md-menu-item'];
  const ROLES = ['button','menuitem','radio','checkbox','link','tab','option','menuitemradio','menuitemcheckbox','listitem'];
  const walk = root => {
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) walk(el.shadowRoot);
      const tag = el.tagName.toLowerCase(), role = el.getAttribute('role') || '';
      if (!CLICKY.includes(tag) && !ROLES.includes(role) && !el.hasAttribute('onclick') && !el.hasAttribute('jsaction')) continue;
      const r = el.getBoundingClientRect();
      if (r.width < 2 || r.height < 2 || r.bottom < 0 || r.right < 0 || r.top > innerHeight || r.left > innerWidth) continue;
      const st = getComputedStyle(el);
      if (st.visibility === 'hidden' || st.display === 'none' || st.opacity === '0') continue;
      const box = tag === 'input' && ['checkbox', 'radio'].includes((el.type || '').toLowerCase());
      let text = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('label') || (box ? '' : el.value) || el.title || '').trim();
      if (!text) { const lab = el.closest('label') || (el.id && root.querySelector('label[for="' + el.id + '"]')); if (lab) text = lab.innerText.trim(); }
      text = text.replace(/\s+/g, ' ').slice(0, 90);
      if (!text && !['input', 'md-radio', 'mwc-radio', 'md-checkbox'].includes(tag)) continue;
      out.push({i: n++, tag, role, text, x: Math.round(r.x + r.width / 2), y: Math.round(r.y + r.height / 2),
                checked: !!(el.checked || el.getAttribute('aria-checked') === 'true' || el.hasAttribute('checked'))});
      if (out.length > 400) return;
    }
  };
  walk(document); return out;
})()"""

TEXT_JS = r"""(() => {
  const parts = [document.body ? document.body.innerText : ''];
  const walk = root => { for (const el of root.querySelectorAll('*')) if (el.shadowRoot) { parts.push(el.shadowRoot.textContent || ''); walk(el.shadowRoot); } };
  walk(document); return parts.join('\n').replace(/[ \t]+/g, ' ').slice(0, 60000);
})()"""


def browser_accounts():
    return read_json(ZOE_BROWSER_FILE, {})


def account_key(email):
    return re.sub(r"[^a-z0-9]+", "_", (email or "main").lower()).strip("_") or "main"


def debug_get(port, path, method="GET", timeout=3):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def zoe_browser(email):
    """Start this account's Zoe browser (or reuse a running one). Returns the port."""
    with BROWSER_LOCK:
        accounts = browser_accounts()
        key = account_key(email)
        entry = accounts.get(key)
        if not entry:
            used = {a["port"] for a in accounts.values()}
            port = next(p for p in range(9333, 9433) if p not in used)
            entry = {"email": email or "", "port": port, "dir": os.path.join(ZOE_BROWSER_HOME, key)}
            accounts[key] = entry
            write_json(ZOE_BROWSER_FILE, accounts)
        try:
            debug_get(entry["port"], "/json/version")
            return entry["port"]
        except Exception:
            pass
        exe = os.environ.get("ZOE_CHROME_EXE") or browser_exe("chrome") or browser_exe("edge")
        if not exe:
            raise RuntimeError(T("Chrome বা Edge পাওয়া যায়নি।", "Chrome or Edge wasn't found."))
        os.makedirs(entry["dir"], exist_ok=True)
        args = [exe, f"--remote-debugging-port={entry['port']}", f"--user-data-dir={entry['dir']}", "--no-first-run",
                "--no-default-browser-check", "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows", "--remote-allow-origins=*"]
        if os.environ.get("ZOE_BROWSER_HEADLESS"):           # Only for testing (without a window)
            args += ["--headless=new", "--no-sandbox"]
        args.append("about:blank")
        subprocess.Popen(args, close_fds=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try:
                debug_get(entry["port"], "/json/version")
                return entry["port"]
            except Exception:
                time.sleep(0.5)
        raise RuntimeError(T("Zoe-র ব্রাউজার চালু হলো না।", "Zoe's browser didn't start."))


def open_page(port, url):
    target = debug_get(port, "/json/new?" + url, method="PUT", timeout=10)
    return Page(target)


def page_targets(port):
    return [t for t in debug_get(port, "/json/list") if t.get("type") == "page"]


def attach_where(port, test):
    for target in page_targets(port):
        if test(target):
            return Page(target)
    return None


# ------------------------------------------------------------------
# Gemini looks at the page and says where to click; Zoe remembers that recipe
# ------------------------------------------------------------------
WEB_RECIPES_FILE = os.path.join(HERE, "web_recipes.json")


def remember_recipe(goal, clicks):
    if not clicks:
        return
    with FILE_LOCK:
        recipes = read_json(WEB_RECIPES_FILE, {})
        recipes[goal] = clicks
        write_json(WEB_RECIPES_FILE, recipes)


def try_recipe(page, goal):
    """Replay the clicks learned before (by their text)."""
    clicks = read_json(WEB_RECIPES_FILE, {}).get(goal)
    if not clicks:
        return False
    for text in clicks:
        if not page.click_text([text], exact=True):
            return False
        time.sleep(1.2)
    return True


def gemini_web_agent(page, goal, max_steps=8, check=None):
    """Until the goal is reached: show the page's buttons and a picture to Gemini, which says what to click."""
    if not gemini_key():
        return False
    clicks = []
    for _ in range(max_steps):
        if check and check():
            remember_recipe(goal, clicks)
            return True
        items = page.elements()[:160]
        listing = "\n".join(f"{e['i']}: <{e['tag']}{' role=' + e['role'] if e['role'] else ''}> {e['text']}"
                            + (" [checked]" if e.get("checked") else "") for e in items)
        prompt = (f"You are operating a web page in a browser for the user. Goal: {goal}\n"
                  f"Already clicked (in order): {clicks or 'nothing'}\n"
                  f"Clickable elements on screen (index: tag text):\n{listing}\n\n"
                  "Look at the screenshot too. Reply ONLY with JSON, one of:\n"
                  '{"action": "click", "i": <index>}\n{"action": "key", "keys": "ctrl+f9"}\n'
                  '{"action": "done"} if the goal is already reached\n{"action": "fail", "reason": "..."} if impossible.\n'
                  "Never enter passwords, never delete anything, never pay.")
        try:
            answer = gemini_look(prompt, page.screenshot())
            data = json.loads(re.search(r"\{.*\}", answer, re.S).group(0))
        except Exception:
            return False
        action = data.get("action")
        if action == "done":
            remember_recipe(goal, clicks)
            return True
        if action == "fail":
            return False
        if action == "click":
            hit = next((e for e in items if e["i"] == data.get("i")), None)
            if not hit:
                return False
            page.click_at(hit["x"], hit["y"])
            clicks.append(hit["text"])
        elif action == "key" and not UNSAFE_PLAN_RE.search(str(data.get("keys", ""))):
            page.key(str(data.get("keys", "")))
            clicks = []                                          # Don't store key presses in recipes
        time.sleep(1.5)
    return bool(check and check())


# ------------------------------------------------------------------
# Colab: open the notebook, pick the runtime, Run all, allow Drive mount, then the next one
# ------------------------------------------------------------------
COLAB_URL = os.environ.get("ZOE_COLAB_URL") or "https://colab.research.google.com/"
COLAB_JOBS_FILE = os.path.join(HERE, "colab_jobs.json")
COLAB_NOTEBOOKS_FILE = os.path.join(HERE, "colab_notebooks.json")
COLAB_WORKERS = {}
COLAB_STOP = set()
RUNTIME_LABELS = {"gpu": ["T4 GPU", "GPU"], "cpu": ["CPU", "None"], "tpu": ["v2-8 TPU", "TPU"],
                  "a100": ["A100 GPU"], "l4": ["L4 GPU"], "t4": ["T4 GPU"]}
WATCH_JS = r"""(() => {
  if (window.__zoeWatch) return true;
  window.__zoeSawRun = false;
  const busy = el => el.classList && (el.classList.contains('running') || el.classList.contains('executing') || el.classList.contains('pending') ||
                                       el.hasAttribute('running') || el.hasAttribute('pending'));
  const watchRoot = root => {
    new MutationObserver(list => { for (const m of list) if (busy(m.target)) window.__zoeSawRun = true; })
      .observe(root, {attributes: true, subtree: true, attributeFilter: ['class', 'running', 'pending']});
    for (const el of root.querySelectorAll('*')) if (el.shadowRoot) watchRoot(el.shadowRoot);
  };
  watchRoot(document); window.__zoeWatch = true; return true;
})()"""
RUNNING_JS = r"""(() => {
  let running = 0, pending = 0;
  const walk = root => { for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) walk(el.shadowRoot);
      const c = el.classList;
      if (c && (c.contains('running') || c.contains('executing') || el.hasAttribute('running') || el.getAttribute('aria-busy') === 'true')) running++;
      if (c && (c.contains('pending') || c.contains('queued') || el.hasAttribute('pending'))) pending++;
  } };
  walk(document);
  return {running, pending, title: document.title, saw: !!window.__zoeSawRun};
})()"""


def colab_jobs():
    return read_json(COLAB_JOBS_FILE, [])


def save_job(job):
    with FILE_LOCK:
        jobs = colab_jobs()
        jobs = [job if j["id"] == job["id"] else j for j in jobs]
        if not any(j["id"] == job["id"] for j in jobs):
            jobs.append(job)
        write_json(COLAB_JOBS_FILE, jobs[-60:])


def notebook_link(name):
    """Link from a name: a remembered one first; the name itself if it's a link; otherwise None (then search Colab's list)."""
    if re.match(r"https?://", name):
        return name
    saved = read_json(COLAB_NOTEBOOKS_FILE, {})
    for key, value in saved.items():
        if key == name.lower() or key.replace(".ipynb", "") == name.lower().replace(".ipynb", ""):
            return value["url"]
    return None


def colab_signed_in(page):
    text = page.text()
    return not re.search(r"\bSign in\b", text[:3000]) or "Runtime" in text


def open_notebook(page, job):
    """Open the notebook: directly with a link, otherwise by matching the name in Colab's "Open notebook" list."""
    link = notebook_link(job["notebook"])
    if link:
        page.call("Page.navigate", url=link)
    else:
        page.call("Page.navigate", url=COLAB_URL)
    for _ in range(40):
        time.sleep(1)
        try:
            text = page.text()
        except Exception:
            continue
        if link and ("Runtime" in text or "রানটাইম" in text):
            return True
        if not link and (job["notebook"].lower() in text.lower() or "Open notebook" in text):
            break
    if link:
        return False
    name = job["notebook"].replace(".ipynb", "")
    if page.click_text([name + ".ipynb", name]):
        for _ in range(30):
            time.sleep(1)
            if "Runtime" in page.text():
                return True
    goal = f"Open the Colab notebook named '{job['notebook']}' from the list of notebooks."
    return gemini_web_agent(page, goal, check=lambda: name.lower() in (page.eval("document.title") or "").lower())


def set_runtime(page, runtime):
    labels = RUNTIME_LABELS.get(runtime)
    if not labels:
        return True
    goal = f"In Google Colab, set the runtime type / hardware accelerator to {labels[0]} and save."
    if try_recipe(page, goal):
        return True
    if page.click_text(["Runtime"], exact=True):
        time.sleep(1)
        if page.click_text(["Change runtime type"]):
            time.sleep(1.5)
            if page.click_text(labels, exact=False):
                time.sleep(0.6)
                if page.click_text(["Save", "OK"], exact=True):
                    remember_recipe(goal, ["Runtime", "Change runtime type", page_label(labels), "Save"])
                    time.sleep(2)
                    return True
    page.key("escape")
    return gemini_web_agent(page, goal)


def page_label(labels):
    return labels[0]


def handle_dialogs(page, port, job):
    """Questions that come up while running: "Run anyway", Drive mount permission, GPU limits."""
    text = page.text()
    if re.search(r"cannot currently connect to a GPU|GPU backend|usage limits", text, re.I):
        raise RuntimeError(T("এই অ্যাকাউন্টে এখন GPU পাওয়া যাচ্ছে না (Colab-এর সীমা)।", "No GPU available on this account right now (Colab limit)."))
    if re.search(r"not authored by Google", text, re.I):
        page.click_text(["Run anyway"])
    if job.get("mount", True) and re.search(r"access your Google Drive|Connect to Google Drive", text, re.I):
        before = {t["id"] for t in page_targets(port)}
        if page.click_text(["Connect to Google Drive"]):
            job["note"] = T("Drive mount-এর অনুমতি দিচ্ছি", "Allowing Drive mount")
            save_job(job)
            approve_drive_popup(port, before, job.get("account", ""))
            job["note"] = T("Drive mount করা হয়েছে", "Drive mounted")
            save_job(job)


def approve_drive_popup(port, before, email):
    """Google's permission pop-up: pick the account → "Select all" → "Continue/Allow"."""
    popup = None
    for _ in range(20):
        time.sleep(1)
        popup = attach_where(port, lambda t: t["id"] not in before and not t.get("url", "").startswith("about:"))
        if popup:
            break
    if not popup:
        return
    try:
        for _ in range(12):
            time.sleep(1.5)
            try:
                text = popup.text()
            except Exception:
                return                                            # Pop-up closed: permission given
            if email and email.lower() in text.lower() and "Choose an account" in text:
                popup.click_text([email])
                continue
            if popup.click_text(["Select all"]):
                time.sleep(0.5)
            if popup.click_text(["Continue", "Allow"], exact=True):
                continue
            if "Choose an account" in text:
                items = [e for e in popup.elements() if "@" in (e.get("text") or "")]
                if items:
                    popup.click_at(items[0]["x"], items[0]["y"])
    finally:
        popup.close()


def wait_until_finished(page, port, job):
    """After Run all: watch whether the cells are running; return when done."""
    started = time.time()
    seen_running = False
    idle_rounds = 0
    while True:
        if job["id"] in COLAB_STOP:
            raise RuntimeError(T("আপনি থামিয়ে দিয়েছেন", "Stopped by you"))
        time.sleep(2 if time.time() - started < 40 else 8)          # Check often at the start
        handle_dialogs(page, port, job)
        state = page.eval(RUNNING_JS) or {}
        busy = state.get("running", 0) + state.get("pending", 0)
        seen_running = seen_running or bool(state.get("saw"))       # The watcher notices it even if it finishes very fast
        if busy:
            seen_running, idle_rounds = True, 0
            continue
        idle_rounds += 1
        if seen_running and idle_rounds >= 3:
            if gemini_key():                                     # Gemini confirms by looking at the image
                try:
                    verdict = gemini_look("This is a Google Colab notebook. Are any cells still running or queued? "
                                          "Answer with one word: RUNNING, DONE or ERROR.", page.screenshot()).upper()
                    if "RUNNING" in verdict:
                        idle_rounds = 0
                        continue
                    if "ERROR" in verdict:
                        job["note"] = T("শেষ হয়েছে, তবে কোথাও error দেখা যাচ্ছে", "Finished, but an error is showing")
                except Exception:
                    pass
            return
        if not seen_running and time.time() - started > 90:
            # Run not detected: never re-run by itself (running training twice is dangerous); report instead
            job["note"] = T("চলা শুরু হয়েছে কি না নিশ্চিত হতে পারিনি, একবার দেখে নিন", "Couldn't confirm the run started; please take a look")
            return


def run_colab_job(job):
    job.update(status="running", started=datetime.datetime.now().isoformat(timespec="seconds"), note="")
    save_job(job)
    page = None
    try:
        port = zoe_browser(job.get("account", ""))
        page = open_page(port, "about:blank")
        page.front()
        if not open_notebook(page, job):
            if not colab_signed_in(page):
                raise RuntimeError(T("Zoe-র এই ব্রাউজারে Google-এ সাইন-ইন করা নেই। খোলা জানালায় একবার সাইন-ইন করে আবার বলুন।",
                                     "Zoe's browser isn't signed in to Google. Sign in once in the open window, then ask again."))
            raise RuntimeError(T(f"'{job['notebook']}' নোটবুক খুঁজে পেলাম না। লিংকটা দিন বা মনে রাখান: "
                                 f"\"mone rekho notebook {job['notebook']} = <Colab লিংক>\"",
                                 f"Couldn't find the notebook '{job['notebook']}'. Give me its link once: "
                                 f"\"remember notebook {job['notebook']} = <Colab link>\""))
        if job.get("runtime"):
            job["note"] = T(f"Runtime: {job['runtime'].upper()}", f"Runtime: {job['runtime'].upper()}")
            save_job(job)
            if not set_runtime(page, job["runtime"]):
                job["note"] = T("Runtime বদলাতে পারিনি, আগেরটাতেই চালাচ্ছি", "Couldn't change the runtime; running on the current one")
        if job.get("run", True):
            page.front()
            page.eval(WATCH_JS)                                   # Watcher that catches the run once it starts
            page.key("ctrl+f9")                                   # Run all
            time.sleep(3)
            handle_dialogs(page, port, job)
            wait_until_finished(page, port, job)
            job["status"] = "done"
        else:
            job["status"] = "opened"
    except Exception as error:
        job["status"] = "failed"
        job["note"] = str(error)[:300]
        log_error()
    finally:
        job["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
        save_job(job)
        if page:
            page.close()
    who = f" ({job['account']})" if job.get("account") else ""
    if job["status"] in ("done", "opened"):
        notify("colab", ("Colab", "Colab"), (f"✅ {job['notebook']}{who} শেষ হয়েছে। {job.get('note', '')}".strip(),
                                            f"✅ {job['notebook']}{who} finished. {job.get('note', '')}".strip()))
    else:
        notify("colab", ("Colab", "Colab"), (f"❌ {job['notebook']}{who}: {job['note']}", f"❌ {job['notebook']}{who}: {job['note']}"))


def colab_worker(account):
    """One account's queue: one after another. Different accounts' queues run at the same time."""
    while True:
        job = next((j for j in colab_jobs() if j.get("account", "") == account and j["status"] == "queued"), None)
        if not job:
            COLAB_WORKERS.pop(account, None)
            return
        if job["id"] in COLAB_STOP:
            job["status"] = "cancelled"
            save_job(job)
            continue
        run_colab_job(job)


def start_colab_workers():
    for job in colab_jobs():
        if job["status"] == "queued" and job.get("account", "") not in COLAB_WORKERS:
            account = job.get("account", "")
            worker = threading.Thread(target=colab_worker, args=(account,), daemon=True)
            COLAB_WORKERS[account] = worker
            worker.start()


COLAB_WORDS = re.compile(r"\b(?:colab|notebooks?|nb|ipynb)\b|কোলাব|নোটবুক", re.I)
COLAB_FILLER = set("""colab e te er in on at the a an my amar notebook notebooks nb run runs koro kore dao chalao chalaw start execute
open kholo khulo with diye dia using use runtime gpu cpu tpu t4 a100 l4 account accounts acc email mail mount drive google permission
please plz ta ti then tarpor and ar also next after porer pore queue q te rakho shuru fully all cells cell full chara without no
mounting dao kore pore ekta duita now it this that these them both first second finally ekhon eta ota ogula
oita eita prothome sheshe tarpore after before প্রথমে পুরো সব কোলাব কোলাবে নোটবুক নোটবুকটা চালাও খোলো দিয়ে তারপর এরপর আর রান করো জিপিইউ
সিপিইউ টিপিইউ অ্যাকাউন্টে অ্যাকাউন্ট ড্রাইভ মাউন্ট ছাড়া এ তে টা""".split())
RUNTIME_WORDS = {"জিপিইউ": "gpu", "সিপিইউ": "cpu", "টিপিইউ": "tpu"}


def runtime_in(text):
    lower = text.lower()
    found = next((r for r in ("a100", "l4", "t4", "tpu", "gpu", "cpu") if re.search(rf"\b{r}\b", lower)), "")
    return found or next((v for k, v in RUNTIME_WORDS.items() if k in lower), "")


LAST_COLAB = {"account": "", "at": 0.0}


def colab_context():
    """Colab was used in the last 15 minutes: follow-ups like "now run ML_LAB" belong to it."""
    return time.time() - LAST_COLAB["at"] < 900


def colab_command(full_text):
    """Reply if it's a Colab command, otherwise None."""
    text = full_text.strip()
    lower = text.lower()
    follow_up = colab_context() and re.search(r"\b(?:run|chalao|chalaw|execute)\b|চালাও|রান", lower) and \
        not re.search(r"youtube|\byt\b|song|gan|gaan|music|video", lower)
    if not COLAB_WORDS.search(lower) and not follow_up:
        return None
    if re.search(r"\b(?:status|obostha|queue|list|ki cholche|what'?s running)\b|অবস্থা|কী চলছে", lower) and \
            not re.search(r"\b(?:run|chalao)\b", lower):
        return colab_status_text()
    if re.search(r"\b(?:cancel|stop|bondho|thamao)\b|থামাও|বন্ধ", lower):
        stopped = 0
        for job in colab_jobs():
            if job["status"] in ("queued", "running"):
                COLAB_STOP.add(job["id"])
                if job["status"] == "queued":
                    job["status"] = "cancelled"
                    save_job(job)
                stopped += 1
        return T(f"Colab-এর {bn(stopped)}টা কাজ থামালাম।", f"Stopped {stopped} Colab job(s).")
    saved = re.match(r"^\s*(?:mone\s+r[ae]kh\w*|remember|save)\s+(?:notebook|nb|নোটবুক)\s+(?P<name>.+?)\s*(?:=|:|is|holo)\s*"
                     r"(?P<url>https?://\S+)\s*$", text, re.I)
    if saved:
        with FILE_LOCK:
            books = read_json(COLAB_NOTEBOOKS_FILE, {})
            books[saved.group("name").strip().lower()] = {"name": saved.group("name").strip(), "url": saved.group("url")}
            write_json(COLAB_NOTEBOOKS_FILE, books)
        return T(f"মনে রাখলাম: নোটবুক '{saved.group('name').strip()}'। এখন বলুন: \"colab e {saved.group('name').strip()} run koro\"",
                 f"Saved notebook '{saved.group('name').strip()}'. Now say: \"run {saved.group('name').strip()} on colab\"")
    if re.search(r"\b(?:sign\s*in|login|log\s*in|account\s+add|add\s+account)\b|সাইন", lower):
        email = (EMAIL_RE.search(text) or [None])[0] if EMAIL_RE.search(text) else ""
        port = zoe_browser(email)
        open_page(port, "https://accounts.google.com/").close()
        return T(f"Zoe-র ব্রাউজার খুললাম{(' (' + email + ')') if email else ''}। এই জানালায় একবার Google-এ সাইন-ইন করুন; পরের বার থেকে লাগবে না।",
                 f"Opened Zoe's browser{(' (' + email + ')') if email else ''}. Sign in to Google once in that window; you won't need to again.")
    wants_run = re.search(r"\b(?:run|chalao|chalaw|execute|start|queue)\b|চালাও|রান", lower)
    wants_open = re.search(r"\b(?:open|kholo|khulo)\b|খোলো", lower)
    if not (wants_run or wants_open):
        return None
    email = EMAIL_RE.search(text)
    account = email.group(0).lower() if email else ""
    if not account:                                        # "on md shawon": a Chrome profile name → its Google account
        for code in ("chrome", "edge"):
            for prof in (browser_profiles(code) if os.name == "nt" else []):
                local = (prof.get("email") or "").split("@")[0].lower()
                for label in {prof.get("name", "").lower(), local} - {""}:
                    if len(label) > 2 and re.search(rf"(?<![\w]){re.escape(label)}(?![\w])", lower) and prof.get("email"):
                        account = prof["email"].lower()
                        text = re.sub(rf"(?i)\b(?:on|in|with|from|e|te|diye|dia|account)?\s*{re.escape(label)}\s*(?:account|e|te|diye)?\b", " ", text)
                        lower = text.lower()
                        break
                if account:
                    break
            if account:
                break
    account = account or (LAST_COLAB["account"] if colab_context() else "") or (setting("colab_account") or "")
    LAST_COLAB.update(account=account, at=time.time())
    runtime = runtime_in(lower)
    mount = not re.search(r"\b(?:no|without)\s+(?:drive|mount)|(?:drive|mount)\s+(?:\w+\s+)?chara|মাউন্ট\s+ছাড়া", lower)
    clean = EMAIL_RE.sub(" ", text)
    pieces = re.split(r"\s*(?:,|;|\btarpor\b|\bthen\b|\bafter that\b|\band then\b|\bar\b|\band\b|তারপর|এরপর)\s*", clean, flags=re.I)
    jobs = []
    for piece in pieces:
        links = re.findall(r"https?://\S+", piece)
        quoted = re.findall(r"[\"“']([^\"”']+)[\"”']", piece)
        if links:
            names = links
        elif quoted:
            names = quoted
        else:
            words = [w for w in re.findall(r"[\w\u0980-\u09FF.\-]+", piece)
                     if w.lower() not in COLAB_FILLER and not w.isdigit() and not w.lower().endswith(("কে", "য়"))]
            names = [" ".join(words)] if words else []
        own_runtime = runtime_in(piece) or runtime
        for name in names:
            if name.strip():
                jobs.append({"notebook": name.strip(), "runtime": own_runtime})
    if not jobs and wants_open and not wants_run:          # just "open colab (on <account>)": open it in the real browser
        where = open_link("https://colab.research.google.com/", f"chrome {account}" if account else full_text)
        return T(f"Colab খুললাম{(' (' + account + ')') if account else ''}{opened_in(where)}।",
                 f"Opened Colab{(' (' + account + ')') if account else ''}{opened_in(where)}.")
    if not jobs:
        return T("কোন নোটবুক চালাবো? যেমন: \"colab e train notebook gpu diye run koro tarpor eval notebook\"",
                 "Which notebook? e.g. \"run train notebook on colab with gpu then eval notebook\"")
    import uuid
    for item in jobs:
        save_job({"id": uuid.uuid4().hex[:8], "notebook": item["notebook"], "runtime": item["runtime"], "account": account,
                  "mount": mount, "run": bool(wants_run), "status": "queued", "note": "",
                  "queued": datetime.datetime.now().isoformat(timespec="seconds")})
    first_time = account_key(account) not in browser_accounts()
    start_colab_workers()
    ahead = [j for j in colab_jobs() if j.get("account", "") == account and j["status"] == "running"]
    order = " → ".join(f"{j['notebook']}{' (' + j['runtime'].upper() + ')' if j['runtime'] else ''}" for j in jobs)
    where = account or T("মূল অ্যাকাউন্ট", "main account")
    wait_note = T(" (আগেরটা শেষ হলে শুরু হবে)", " (starts after the current one finishes)") if ahead else ""
    if first_time:
        wait_note += T(f"\n⚠️ {where}-এর জন্য Zoe-র ব্রাউজার প্রথমবার খুলছে — যে জানালা আসবে তাতে একবার Google-এ সাইন-ইন করুন, "
                       f"তারপর নোটবুক নিজেই চলবে। (আপনার সাধারণ Chrome-এর লগইন এখানে কাজে লাগে না, কারণ Chrome নিরাপত্তার জন্য সেটা নিয়ন্ত্রণ করতে দেয় না।)",
                       f"\n⚠️ Zoe's browser is opening for {where} for the first time — sign in to Google once in the window that "
                       f"appears, then the notebooks run by themselves. (Your normal Chrome login can't be used: Chrome doesn't allow "
                       f"controlling it, for security.)")
    if not wants_run:
        return T(f"Zoe-র ব্রাউজারে খুলছি [{where}]: {order}{wait_note}।", f"Opening in Zoe's browser [{where}]: {order}{wait_note}.")
    return T(f"Colab সারিতে রাখলাম [{where}]: {order}{wait_note}। একটা শেষ হলে নিজেই পরেরটা শুরু করবো, আর 🔔-তে জানাবো। "
             f"এর মাঝে অন্য কাজও বলতে পারেন।",
             f"Queued on Colab [{where}]: {order}{wait_note}. I'll start the next one when each finishes and tell you in 🔔. "
             f"You can keep giving me other commands meanwhile.")


def colab_status_text():
    jobs = [j for j in colab_jobs() if j["status"] in ("queued", "running")] or colab_jobs()[-6:]
    if not jobs:
        return T("Colab-এ কিছু চলছে না।", "Nothing is running on Colab.")
    marks = {"queued": "⏳", "running": "▶", "done": "✅", "failed": "❌", "cancelled": "⏹", "opened": "📂"}
    return T("Colab:\n", "Colab:\n") + "\n".join(
        f"{marks.get(j['status'], '•')} {j['notebook']}{' (' + j['runtime'].upper() + ')' if j.get('runtime') else ''}"
        f"{' · ' + j['account'] if j.get('account') else ''}{' · ' + j['note'] if j.get('note') else ''}" for j in jobs)



def colab_resume():
    """Put jobs that were running when Zoe closed back in the queue, then start the queue."""
    with FILE_LOCK:
        jobs = colab_jobs()
        for job in jobs:
            if job["status"] == "running":
                job["status"] = "queued"
                job["note"] = T("Zoe আবার চালু হওয়ায় নতুন করে শুরু", "Restarted after Zoe reopened")
        write_json(COLAB_JOBS_FILE, jobs)
    start_colab_workers()

# ------------------------------------------------------------------
# App info, skills/routines/notes management, data
# ------------------------------------------------------------------
def about_info():
    try:
        rows = read_examples()
    except OSError:
        rows = []
    notes = read_notes()
    return {
        "name": name(), "version": APP_VERSION, "creator": CREATOR_FULL_NAME,
        "examples": len(rows), "kinds": len({i for _, i in rows}),
        "skills": len(custom_skills()), "routines": len(routines()),
        "chats": len(list_chats()), "memory": len(load_memory()), "notes": len(notes),
        "folder": HERE, "update": update_info(),
    }


def read_notes():
    try:
        with open(NOTES_FILE, encoding="utf-8") as f:
            return [line.rstrip("\n") for line in f if line.strip()]
    except OSError:
        return []


def write_notes(lines):
    with FILE_LOCK, open(NOTES_FILE, "w", encoding="utf-8") as f:
        f.writelines(line + "\n" for line in lines)


def delete_skill(skill_id):
    with FILE_LOCK:
        skills = custom_skills()
        if skill_id not in skills:
            return False
        del skills[skill_id]
        write_json(SKILLS_FILE, skills)
        if os.path.exists(DATA_FILE):
            save_examples([r for r in read_examples() if r[1] != skill_id])  # Remove its examples too
    train_in_background(0.2)
    return True


def delete_routine(routine_name):
    with FILE_LOCK:
        data = routines()
        if routine_name not in data:
            return False
        del data[routine_name]
        write_json(ROUTINES_FILE, data)
    return True


def clear_data(what):
    """Delete data. what: chats / memory / habits / notes / unknown / notifications / learning"""
    import shutil
    with FILE_LOCK:
        if what == "chats":
            shutil.rmtree(CHATS_DIR, ignore_errors=True)
        elif what == "memory":
            for path in (CONVO_FILE,):
                if os.path.exists(path):
                    os.remove(path)
            CHAT_MEMORY.clear()
        elif what == "habits" and os.path.exists(HABITS_FILE):
            os.remove(HABITS_FILE)
        elif what == "notes":
            write_notes([])
        elif what == "unknown" and os.path.exists(UNKNOWN_FILE):
            os.remove(UNKNOWN_FILE)
        elif what == "notifications":
            write_json(NOTIFICATIONS_FILE, [])
        elif what == "learning":
            if not os.path.exists(BACKUP_FILE):
                return False
            shutil.copy(BACKUP_FILE, DATA_FILE)       # Go back to the first-day commands.csv
        else:
            return False
    if what == "learning":
        seed_chat_examples()
        train()
    return True


def export_chats():
    chats = []
    if os.path.isdir(CHATS_DIR):
        for item in sorted(os.listdir(CHATS_DIR)):
            if item.endswith(".json"):
                chat = read_json(os.path.join(CHATS_DIR, item), None)
                if chat:
                    chats.append(chat)
    return {"app": name(), "version": APP_VERSION, "exported": datetime.datetime.now().isoformat(timespec="seconds"),
            "chats": chats}


# ------------------------------------------------------------------
# Separate chats
# ------------------------------------------------------------------
CHAT_ID = re.compile(r"^[a-z0-9-]{6,40}$")
IMAGE_NAME = re.compile(r"^[a-z0-9_-]{6,60}\.(?:jpg|png|webp)$")


def chat_file(chat_id):
    if not chat_id or not CHAT_ID.match(chat_id):
        return None
    return os.path.join(CHATS_DIR, chat_id + ".json")


def load_chat(chat_id):
    path = chat_file(chat_id)
    return read_json(path, None) if path else None


def save_chat(chat):
    os.makedirs(CHATS_DIR, exist_ok=True)
    with FILE_LOCK:
        write_json(chat_file(chat["id"]), chat)


def create_chat():
    import uuid
    now = datetime.datetime.now().isoformat(timespec="seconds")
    chat = {"id": datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6],
            "title": "", "created": now, "updated": now, "messages": []}
    save_chat(chat)
    return chat


def list_chats():
    chats = []
    if os.path.isdir(CHATS_DIR):
        for name in os.listdir(CHATS_DIR):
            if name.endswith(".json"):
                chat = read_json(os.path.join(CHATS_DIR, name), None)
                if chat and chat.get("messages"):
                    chats.append({"id": chat["id"], "title": chat.get("title") or "…",
                                  "updated": chat.get("updated", "")})
    return sorted(chats, key=lambda c: c["updated"], reverse=True)


def store_image(data_url):
    """Save the image as a file in chats/images and return its path."""
    import base64
    import uuid
    match = re.match(r"data:image/(jpeg|jpg|png|webp);base64,(.+)", data_url or "", re.S)
    if not match:
        return None
    extension = {"jpeg": "jpg"}.get(match.group(1), match.group(1))
    name = f"{datetime.datetime.now():%Y%m%d%H%M%S}_{uuid.uuid4().hex[:8]}.{extension}"
    os.makedirs(CHAT_IMAGES_DIR, exist_ok=True)
    with open(os.path.join(CHAT_IMAGES_DIR, name), "wb") as f:
        f.write(base64.b64decode(match.group(2)))
    return "/img/" + name


def record(chat_id, user_text, result, user_image=None):
    """Append the user's message and Zoe's reply to the chat file."""
    with FILE_LOCK:
        chat = load_chat(chat_id)
        if chat is None:
            return None
        now = datetime.datetime.now().isoformat(timespec="seconds")
        if user_text is not None:
            message = {"role": "user", "text": user_text, "time": now}
            if user_image:
                message["image"] = store_image(user_image)
            chat["messages"].append(message)
            if not chat.get("title"):
                title = re.sub(r"\s+", " ", user_text).strip() or T("ছবি", "Image")
                chat["title"] = title[:48] + ("…" if len(title) > 48 else "")
        for step in result.get("steps", []):
            message = {"role": "bot", "time": now, "text": step.get("reply", "")}
            for key in ("gemini", "memory", "label", "confidence", "intent"):
                if step.get(key):
                    message[key] = step[key]
            if step.get("image"):
                message["image"] = store_image(step["image"])
            chat["messages"].append(message)
        chat["updated"] = now
        save_chat(chat)
        return chat


def delete_chat(chat_id):
    chat = load_chat(chat_id)
    if not chat:
        return False
    for m in chat.get("messages", []):
        name = (m.get("image") or "").removeprefix("/img/")
        if name and IMAGE_NAME.match(name):
            try:
                os.remove(os.path.join(CHAT_IMAGES_DIR, name))
            except OSError:
                pass
    os.remove(chat_file(chat_id))
    return True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, content_type="application/json"):
        if not isinstance(body, str):
            body = json.dumps(body, ensure_ascii=False)
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path, content_type):
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=86400")
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        if AUTH_DISABLED:
            return True
        if self.headers.get("X-Zoe-Token") == TOKEN:
            return True
        cookies = self.headers.get("Cookie", "")
        return any(part.strip() == f"zoe_token={TOKEN}" for part in cookies.split(";"))

    def deny(self):
        page = ("<!DOCTYPE html><meta charset='utf-8'><title>Zoe</title>"
                "<body style='font-family:Segoe UI,Nirmala UI,sans-serif;background:#16132B;color:#EDEAF7;"
                "display:grid;place-items:center;height:100vh;margin:0;text-align:center'>"
                "<div><h2>🔒 Zoe</h2><p>ডেস্কটপের Zoe আইকন থেকে খুলুন।<br>Please open Zoe from its desktop icon.</p></div>")
        data = page.encode("utf-8")
        self.send_response(403)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        LOCAL.lang = "en" if "lang=en" in self.path else "bn"
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if (query.get("token") or [""])[0] == TOKEN:        # Opened from the icon: keep the key in a cookie
            self.send_response(302)
            self.send_header("Set-Cookie", f"zoe_token={TOKEN}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000")
            self.send_header("Location", "/?listen=1" if query.get("listen") else "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.path = self.path.split("?")[0]
        if self.path not in PUBLIC_PATHS and not self.authorized():
            self.deny()
            return
        if self.path.startswith("/img/"):
            img_name = self.path.removeprefix("/img/")
            path = os.path.join(CHAT_IMAGES_DIR, img_name)
            if IMAGE_NAME.match(img_name) and os.path.exists(path):
                kind = ("image/png" if img_name.endswith(".png")
                        else "image/webp" if img_name.endswith(".webp") else "image/jpeg")
                self.send_file(path, kind)
            else:
                self.send_error(404)
        elif self.path == "/whatsnew":
            self.reply({"news": whats_new()})
        elif self.path == "/chats/search":
            self.reply(search_chats((query.get("q") or [""])[0]))
        elif self.path == "/wake":
            WAKE_STATE["ui_seen"] = time.time()
            self.reply({"count": WAKE_STATE["count"], "status": WAKE_STATE["status"], "error": WAKE_STATE["error"]})
        elif self.path == "/chats":
            self.reply(list_chats())
        elif self.path == "/settings":
            data = settings()
            key = saved_gemini_key()
            data.update(has_key=bool(key), key_hint=(key[:4] + "…" + key[-4:]) if key and len(key) > 10 else "",
                        voices=SPEECH_VOICES, autostart=autostart_enabled(), windows=(os.name == "nt"),
                        installed=FROZEN,
                        browsers=[{"code": c, "name": BROWSER_NAMES[c], "profiles": browser_profiles(c)}
                                  for c in BROWSERS if os.name != "nt" or browser_exe(c)])
            self.reply(data)
        elif self.path == "/notifications":
            items = read_json(NOTIFICATIONS_FILE, [])
            shown = [dict(i, title=pick(i.get("title", "")), text=pick(i.get("text", ""))) for i in reversed(items)][:60]
            self.reply({"items": shown, "unread": sum(not i.get("read") for i in items),
                        "reminders": sorted(read_json(REMINDERS_FILE, []), key=lambda i: i["due"])})
        elif self.path == "/about":
            self.reply(about_info())
        elif self.path == "/manage":
            skill_names = dict(SKILL_TYPES) if getattr(LOCAL, "lang", "bn") != "en" else dict(SKILL_TYPES_EN)
            shared = shared_data() if setting("use_shared") else {"skills": {}, "routines": {}}
            self.reply({"skills": [{"id": k, "name": v["name"], "type": skill_names.get(v["type"], v["type"]),
                                    "value": v["value"]} for k, v in custom_skills().items()],
                        "routines": [{"name": k, "commands": v} for k, v in routines().items()],
                        "facts": load_facts(),
                        "contacts": [dict(v, key=k) for k, v in load_contacts().items()],
                        "colab": colab_jobs()[-12:], "colab_accounts": [a.get("email") or "" for a in browser_accounts().values()],
                        "colab_notebooks": list(read_json(COLAB_NOTEBOOKS_FILE, {}).values()),
                        "schedules": [{"id": i["id"], "when": describe_days(i["days"]) + " " + clock_label(*map(int, i["time"].split(":"))),
                                       "command": i["command"], "kind": i["kind"]} for i in read_json(SCHEDULES_FILE, [])],
                        "shared_skills": [{"name": v["name"], "type": skill_names.get(v["type"], v["type"]),
                                           "value": v["value"], "owner": v.get("owner", "")} for v in shared["skills"].values()],
                        "shared_routines": [{"name": k, "commands": v["commands"], "owner": v.get("owner", "")}
                                            for k, v in shared["routines"].items()],
                        "notes": read_notes()})
        elif self.path == "/shared":
            self.reply(shared_info())
        elif self.path == "/data/location":
            self.reply({"current": HERE, "local_home": LOCAL_HOME, "moved": os.path.normcase(HERE) != os.path.normcase(LOCAL_HOME),
                        "size": data_size(), "missing": MISSING_LOCATION, "places": storage_places(),
                        "windows": os.name == "nt"})
        elif self.path == "/data/export":
            data = json.dumps(export_chats(), ensure_ascii=False, indent=1).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{name()}-chats-{datetime.date.today()}.json"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/chat":
            chat = load_chat((query.get("id") or [""])[0])
            self.reply(chat or {"error": "not found"})
        elif self.path in ("/icon-192.png", "/icon-512.png"):
            import base64
            data = base64.b64decode(ICON_192 if "192" in self.path else ICON_512)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/manifest.json":
            self.reply({"name": name(), "short_name": name(), "start_url": "/", "display": "standalone",
                        "background_color": "#16132B", "theme_color": "#16132B",
                        "icons": [{"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},
                                  {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}]},
                       "application/manifest+json")
        elif self.path in ("/logo.svg", "/favicon.ico"):
            self.reply(LOGO_SVG, "image/svg+xml")
        elif self.path == "/status":
            status = dict(GEMINI_STATUS)
            status["detail"] = pick(status.get("detail", ""))
            if not gemini_key():
                status.update(state="nokey", detail=T("সেটিংসে Gemini বন্ধ করা আছে", "Gemini is turned off in Settings")
                              if saved_gemini_key() else T("Gemini key দেওয়া নেই (সেটিংস → Zoe ও Gemini)",
                                                           "No Gemini key yet (Settings → Zoe & Gemini)"))
            status["memory"] = len(load_memory())
            self.reply(status)
        elif self.path == "/phone":
            self.reply({"link": phone_link(), "hub": bool(hub_url()), "connected": time.time() - PHONE_STATE["connected"] < 90,
                        "used": PHONE_STATE["last"] > 0, "error": PHONE_STATE["error"]})
        elif self.path == "/suggest":
            self.reply(suggestions())
        elif self.path == "/intents":
            self.reply({"intents": all_intent_names(), "types": T(SKILL_TYPES, SKILL_TYPES_EN)})
        else:
            page = (PAGE.replace("__ASSISTANT_NAME__", name())
                        .replace("__CREATOR_NAMES__", json.dumps(CREATOR_SHORT_NAMES, ensure_ascii=False)))
            self.reply(page, "text/html")

    def do_POST(self):
        if not self.authorized():
            self.deny()
            return
        watchdog = threading.Timer(60, report_stuck, args=(self.path, threading.get_ident()))
        watchdog.daemon = True
        watchdog.start()
        try:
            self.handle_post()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass                                          # The window already closed; nobody to take the answer
        except Exception as error:
            log_error()
            message = (T("⚠️ ভেতরে একটা সমস্যা হয়েছে: ", "⚠️ Something went wrong inside: ") + f"{type(error).__name__}: {error}\n"
                       + T("পুরো বিবরণ error_log.txt ফাইলে আছে।", "Full details are in error_log.txt."))
            try:
                self.reply({"steps": [{"text": "", "intent": None, "reply": message}]})
            except Exception:
                pass
        finally:
            watchdog.cancel()

    def handle_post(self):
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length) or b"{}")
        LOCAL.lang = "en" if request.get("lang") == "en" else "bn"
        LAST_LANG[0] = LOCAL.lang
        text = request.get("text", "")
        chat_id = request.get("chat_id")
        LOCAL.chat_id = chat_id if load_chat(chat_id) else None

        def answer(result, user_text=None, user_image=None):
            """Send the reply, and save it too when a chat is active."""
            if LOCAL.chat_id:
                record(LOCAL.chat_id, user_text, result, user_image)
            self.reply(result)

        if self.path == "/settings":
            changes = request.get("changes") or {}
            result = update_settings(changes)
            if set(changes) & {"share_commands", "share_skills", "share_memory", "contributor_name"}:
                threading.Thread(target=lambda: export_shared(force=True), daemon=True).start()
            if "use_shared" in changes:
                threading.Thread(target=train, daemon=True).start()
            self.reply(result)
        elif self.path == "/settings/key":
            key = re.sub(r"\s+", "", request.get("key", ""))
            with FILE_LOCK, open(GEMINI_KEY_FILE, "w", encoding="utf-8") as f:
                f.write(key)
            if key:
                threading.Thread(target=refresh_models_in_background, daemon=True).start()
            self.reply({"ok": True, "has_key": bool(key)})
        elif self.path == "/gemini/test":
            try:
                call_gemini("Reply with just: OK")
                self.reply({"ok": True, "model": GEMINI_STATUS.get("model", "")})
            except Exception as error:
                self.reply({"ok": False, "error": str(error)})
        elif self.path == "/notifications/read":
            with FILE_LOCK:
                items = read_json(NOTIFICATIONS_FILE, [])
                for item in items:
                    item["read"] = True
                write_json(NOTIFICATIONS_FILE, items)
            self.reply({"ok": True})
        elif self.path == "/reminders/cancel":
            self.reply({"ok": cancel_reminder(request.get("id"))})
        elif self.path == "/skills/delete":
            self.reply({"ok": delete_skill(request.get("id"))})
        elif self.path == "/selfcheck":
            self.reply({"items": self_check()})
        elif self.path == "/whatsnew/seen":
            update_settings({"seen_version": APP_VERSION})
            self.reply({"ok": True})
        elif self.path == "/colab/cancel":
            COLAB_STOP.add(request.get("id", ""))
            for job in colab_jobs():
                if job["id"] == request.get("id") and job["status"] == "queued":
                    job["status"] = "cancelled"
                    save_job(job)
            self.reply({"ok": True})
        elif self.path == "/colab/signin":
            try:
                port = zoe_browser(str(request.get("email", "")).strip().lower())
                open_page(port, "https://accounts.google.com/").close()
                self.reply({"ok": True})
            except Exception as error:
                self.reply({"ok": False, "error": str(error)})
        elif self.path == "/contacts/delete":
            self.reply({"ok": delete_contact(request.get("key", ""))})
        elif self.path == "/contacts/add":
            platform, value = request.get("platform"), str(request.get("value", "")).strip()
            person = str(request.get("name", "")).strip()
            if platform in PLATFORMS and person and value:
                save_contact(person, platform, value)
                self.reply({"ok": True})
            else:
                self.reply({"ok": False})
        elif self.path == "/facts/delete":
            self.reply({"ok": delete_fact(request.get("id"))})
        elif self.path == "/facts/add":
            self.reply({"ok": bool(add_fact(str(request.get("text", ""))))})
        elif self.path == "/schedules/delete":
            self.reply({"ok": delete_schedule(request.get("id"))})
        elif self.path == "/routines/delete":
            self.reply({"ok": delete_routine(request.get("name"))})
        elif self.path == "/notes/delete":
            notes = read_notes()
            index = request.get("index")
            ok = isinstance(index, int) and 0 <= index < len(notes)
            if ok:
                del notes[index]
                write_notes(notes)
            self.reply({"ok": ok})
        elif self.path == "/data/clear":
            self.reply({"ok": clear_data(request.get("what"))})
        elif self.path == "/data/open":
            try:
                os.startfile(HERE)
                self.reply({"ok": True})
            except Exception as error:
                self.reply({"ok": False, "error": str(error)})
        elif self.path == "/chats/new":
            self.reply(create_chat())
        elif self.path == "/chats/rename":
            with FILE_LOCK:
                chat = load_chat(request.get("id"))
                if chat:
                    chat["title"] = (request.get("title") or "").strip()[:80] or chat.get("title", "")
                    save_chat(chat)
            self.reply({"ok": bool(chat)})
        elif self.path == "/phone/new":
            if request.get("reset"):
                try:
                    os.remove(PHONE_KEY_FILE)                 # New key: the phone with the old link can't get in any more
                except OSError:
                    pass
            self.reply({"link": phone_link(phone_key(create=True)), "hub": bool(hub_url())})
        elif self.path == "/chats/delete":
            self.reply({"ok": delete_chat(request.get("id"))})
        elif self.path == "/command":
            shown = text if not request.get("confirmed") else None   # When confirming, don't store the same message twice
            answer(run_chain(text, bool(request.get("confirmed"))), shown)
        elif self.path == "/look":
            image = request.get("image", "")
            shown = text.strip() or T("এই ছবিতে কী আছে?", "What is in this image?")
            try:
                reply_text = gemini_look(text, image)
                answer({"steps": [{"text": text, "intent": None, "gemini": True, "reply": reply_text}]}, shown, image)
            except Exception as error:
                log_error()
                answer({"steps": [{"text": text, "intent": None, "reply": f"⚠️ {error}"}]}, shown, image)
        elif self.path == "/speak":
            try:
                self.reply({"audio": gemini_speak(text)})
            except Exception as error:
                log_error()
                self.reply({"error": str(error)})
        elif self.path == "/new_skill":
            try:
                key = create_skill(request.get("name", ""), request.get("type", ""), request.get("value", ""))
                for example in re.split(r"[\n|]", request.get("examples", "")):
                    if example.strip():
                        learn(example, key)  # Other ways of saying the same task
            except ValueError as error:
                self.reply({"steps": [{"text": text, "intent": None, "unknown": True,
                                       "reply": T("বানাতে পারিনি: ", "Couldn't create it: ") + str(error)}]})
                return
            answer(teach_and_run(text, key))
        elif self.path == "/teach" and request.get("intent") in all_intent_names():
            answer(teach_and_run(text, request["intent"]))
        elif self.path == "/learn" and request.get("intent") in all_intent_names():
            if learn(text, request["intent"]):
                train_in_background()
            self.reply({"ok": True})
        elif self.path == "/app/autostart":
            try:
                self.reply({"ok": True, "enabled": set_autostart(bool(request.get("enabled")))})
            except Exception as error:
                log_error()
                self.reply({"ok": False, "enabled": autostart_enabled(), "error": str(error)})
        elif self.path == "/shared/connect":
            try:
                folder = connect_shared(request.get("path", ""))
                self.reply({"ok": True, "folder": folder})
            except Exception as error:
                log_error()
                self.reply({"ok": False, "error": str(error)})
        elif self.path == "/shared/leave":
            if hub_url():
                hub_leave()
            else:
                leave_shared()
            self.reply({"ok": True})
        elif self.path == "/hub/claim":
            try:
                self.reply({"ok": hub_claim()})
            except Exception as error:
                self.reply({"ok": False, "error": str(error)})
        elif self.path.startswith("/hub/admin/"):
            action = self.path.removeprefix("/hub/admin/")
            allowed = {"list": [], "person": ["cid"], "remove": ["cid", "kind", "key"], "block": ["cid", "blocked"],
                       "review": ["on"], "approve": ["cid"], "reject": ["cid"]}
            if action not in allowed:
                self.reply({"ok": False, "error": "unknown"})
            else:
                try:
                    self.reply(hub_admin(action, **{k: request.get(k) for k in allowed[action]}))
                except Exception as error:
                    self.reply({"ok": False, "error": str(error)})
        elif self.path == "/hub/connect":
            try:
                self.reply({"ok": True, "url": hub_connect(request.get("url", ""))})
            except Exception as error:
                log_error()
                self.reply({"ok": False, "error": str(error)})
        elif self.path == "/shared/sync":
            if hub_url():
                hub_release(force=True)                  # Check for a new installer and invite link right away too
            ok = sync_shared_now()
            if ok:
                export_shared(force=True)
            self.reply({"ok": ok, "error": SYNC_STATE["error"]})
        elif self.path == "/data/pick":
            try:
                self.reply({"ok": True, "path": pick_folder()})
            except Exception as error:
                self.reply({"ok": False, "error": str(error)})
        elif self.path == "/data/move":
            try:
                result = move_data(request.get("path", ""), bool(request.get("use_existing")))
            except Exception as error:
                log_error()
                result = {"ok": False, "error": str(error)}
            self.reply(result)
            if result.get("ok"):
                restart_app()
        elif self.path == "/app/update":
            self.reply({"ok": start_update()})
        elif self.path == "/open_link":
            link = request.get("url", "")
            ok = link.startswith(("https://aistudio.google.com/", "https://ai.google.dev/", "whatsapp://send?text=", "mailto:?subject=Zoe&"))   # Only known safe pages
            if ok:
                open_link(link)                           # In the preferred browser, where Google is signed in
            self.reply({"ok": ok})
        elif self.path == "/app/quit":
            self.reply({"ok": True})
            quit_app()
        else:
            self.send_error(404)


# ------------------------------------------------------------------
# Windows app: starting, closing, starting with Windows
# ------------------------------------------------------------------
STARTUP_LINK = os.path.join(os.environ.get("APPDATA", ""), "Microsoft", "Windows", "Start Menu", "Programs",
                            "Startup", "Zoe.lnk")


def launch_command():
    """The real program that starts Zoe and its arguments."""
    if FROZEN:
        return sys.executable, ""
    pythonw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    return (pythonw if os.path.exists(pythonw) else sys.executable), f'"{os.path.abspath(__file__)}"'


def autostart_enabled():
    return os.path.exists(STARTUP_LINK)


def set_autostart(enabled):
    """Whether Zoe starts with Windows (add/remove a shortcut in the Startup folder)."""
    if not enabled:
        if os.path.exists(STARTUP_LINK):
            os.remove(STARTUP_LINK)
        return False
    target, args = launch_command()
    script = ("$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:ZOE_LINK); "
              "$s.TargetPath = $env:ZOE_TARGET; $s.Arguments = $env:ZOE_ARGS; "
              "$s.WorkingDirectory = $env:ZOE_DIR; $s.Description = 'Zoe'; $s.Save()")
    env = dict(os.environ, ZOE_LINK=STARTUP_LINK, ZOE_TARGET=target, ZOE_ARGS=args + " --background",
               ZOE_DIR=os.path.dirname(target))
    subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return autostart_enabled()


# ------------------------------------------------------------------
# Where data lives: this PC, Google Drive, OneDrive or another drive
# ------------------------------------------------------------------
DATA_ITEMS = ["commands.csv", "commands_backup.csv", "my_model.joblib", "notes.txt", "unknown.txt", "habits.json",
              "routines.json", "custom_skills.json", "conversations.jsonl", "gemini_key.txt", "gemini_models.json",
              "settings.json", "reminders.json", "notifications.json", "error_log.txt", "chats"]


def item_size(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def data_size(folder=None):
    folder = folder or HERE
    return sum(item_size(os.path.join(folder, i)) for i in DATA_ITEMS if os.path.exists(os.path.join(folder, i)))


def storage_places():
    """Find places on this PC suitable for Zoe's data."""
    places, seen = [], set()

    def add(kind, label, path):
        path = os.path.normpath(path)
        if os.path.isdir(path) and path.lower() not in seen:
            seen.add(path.lower())
            try:
                free = shutil.disk_usage(path).free
            except OSError:
                free = None
            places.append({"kind": kind, "label": label, "path": path, "free": free})

    if os.name == "nt":
        import string
        home = os.path.expanduser("~")
        for letter in string.ascii_uppercase:
            for folder in ("My Drive", "আমার ড্রাইভ"):
                add("google", "Google Drive", f"{letter}:\\{folder}")
        for folder in ("Google Drive", "My Drive"):
            add("google", "Google Drive", os.path.join(home, folder))
        for env in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
            if os.environ.get(env):
                add("onedrive", "OneDrive", os.environ[env])
        for letter in string.ascii_uppercase[3:]:          # D: to Z:
            root = f"{letter}:\\"
            if os.path.isdir(root) and not any(p["path"].lower().startswith(root.lower()) for p in places):
                add("drive", f"{letter}: drive", root)
    return places


def pick_folder():
    """Open Windows' folder picker. None if cancelled."""
    script = ("[Console]::OutputEncoding = [Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; "
              "$f = New-Object System.Windows.Forms.FolderBrowserDialog; $f.Description = $env:ZOE_TITLE; "
              "$f.ShowNewFolderButton = $true; $owner = New-Object System.Windows.Forms.Form -Property @{TopMost = $true}; "
              "if ($f.ShowDialog($owner) -eq 'OK') { $f.SelectedPath }")
    result = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", script], capture_output=True,
                            env=dict(os.environ, ZOE_TITLE=T(f"{name()}-র ডেটা কোথায় রাখবো?", f"Where should {name()} keep its data?")),
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    path = result.stdout.decode("utf-8", "replace").strip()
    return path or None


def move_data(target, use_existing=False):
    """Move all data to the new folder. Stops to ask if Zoe data already exists there."""
    target = os.path.normpath(os.path.abspath(target))
    if os.path.normcase(target) == os.path.normcase(os.path.normpath(LOCAL_HOME)):
        dest = target                                   # Back to this PC's original place
    else:
        dest = target if os.path.basename(target).lower() == "zoe" else os.path.join(target, "Zoe")
    if os.path.normcase(dest) == os.path.normcase(os.path.normpath(HERE)):
        return {"ok": False, "error": T("ডেটা এখন এখানেই আছে।", "The data is already here.")}
    os.makedirs(dest, exist_ok=True)
    probe = os.path.join(dest, ".zoe_write_test")
    with open(probe, "w") as f:
        f.write("ok")
    os.remove(probe)

    existing = os.path.exists(os.path.join(dest, "commands.csv"))
    if existing and not use_existing:
        return {"ok": False, "existing": True, "dest": dest}

    with FILE_LOCK:
        if not existing:
            for item in DATA_ITEMS:
                source = os.path.join(HERE, item)
                if not os.path.exists(source):
                    continue
                if os.path.isdir(source):
                    shutil.copytree(source, os.path.join(dest, item), dirs_exist_ok=True)
                else:
                    shutil.copy2(source, os.path.join(dest, item))
            for item in DATA_ITEMS:                       # Verify everything copied correctly
                source = os.path.join(HERE, item)
                if os.path.exists(source) and item_size(source) != item_size(os.path.join(dest, item)):
                    raise RuntimeError(T(f"'{item}' ঠিকমতো কপি হয়নি, কিছু মোছা হয়নি।", f"'{item}' did not copy correctly; nothing was deleted."))
        # Remember the new path
        if os.path.normcase(dest) == os.path.normcase(os.path.normpath(LOCAL_HOME)):
            if os.path.exists(LOCATION_FILE):
                os.remove(LOCATION_FILE)
        else:
            with open(LOCATION_FILE, "w", encoding="utf-8") as f:
                f.write(dest)
        if not existing:                                  # Delete from the old place to free space
            for item in DATA_ITEMS:
                source = os.path.join(HERE, item)
                try:
                    if os.path.isdir(source):
                        shutil.rmtree(source)
                    elif os.path.exists(source):
                        os.remove(source)
                except OSError:
                    pass
    return {"ok": True, "dest": dest, "used_existing": existing}


def restart_app():
    """Restart Zoe (to pick up the new data folder)."""
    target, args = launch_command()
    command = [target] + ([os.path.abspath(__file__)] if not FROZEN else []) + ["--background", "--restarting"]
    if not FROZEN:
        command.append("--tray")
    subprocess.Popen(command, cwd=os.path.dirname(target) if FROZEN else os.path.dirname(os.path.abspath(__file__)),
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
    quit_app()


def quit_app():
    """Close Zoe completely."""
    threading.Timer(0.3, lambda: os._exit(0)).start()


def run_tray(url):
    """Zoe's icon next to the clock (system tray): open and close. False without pystray."""
    try:
        import base64
        import io
        import pystray
        from PIL import Image
    except ImportError:
        return False
    image = Image.open(io.BytesIO(base64.b64decode(ICON_192)))
    menu = pystray.Menu(
        pystray.MenuItem(lambda item: T(f"{name()} খুলুন", f"Open {name()}"), lambda: open_window(url), default=True),
        pystray.MenuItem(lambda item: T("বন্ধ করুন", "Quit"), lambda icon: (icon.stop(), quit_app())),
    )
    pystray.Icon("Zoe", image, name(), menu).run()
    return True


def open_window(url, listen=False):
    """Open an app-like window with Edge's 'app mode' (with the secret key)."""
    url = f"{url}/?token={TOKEN}" + ("&listen=1" if listen else "")
    try:
        subprocess.Popen(["cmd", "/c", "start", "", "msedge", f"--app={url}", "--window-size=980,760"])
    except Exception:
        webbrowser.open(url)


def first_run_setup():
    """On first run, put the starter examples in the data folder."""
    bundled = os.path.join(BUNDLE, "commands.csv")
    if not os.path.exists(DATA_FILE) and os.path.exists(bundled):
        shutil.copy(bundled, DATA_FILE)


def probe(url):
    """Who owns this port? 'mine' (this user's Zoe), 'other' (another user's), 'free'."""
    try:
        request = urllib.request.Request(url + "/status", headers={"X-Zoe-Token": TOKEN})
        with urllib.request.urlopen(request, timeout=2) as response:
            return "mine" if response.status == 200 else "other"
    except urllib.error.HTTPError:
        return "other"
    except Exception:
        return "free"


def already_running(url):
    """Is this user's Zoe already running?"""
    return probe(url) == "mine"


def main():
    global model
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if "--uninstall" in sys.argv:                     # Uninstall from Windows' Apps list
        if FROZEN and os.name == "nt":
            uninstall_app()
        return

    global PORT
    for candidate in range(PORT, PORT + 10):          # Don't enter another user's Zoe door
        state = probe(f"http://127.0.0.1:{candidate}")
        if state in ("mine", "free"):
            PORT = candidate
            break
    url = f"http://127.0.0.1:{PORT}"
    APP_URL[0] = url
    background = "--background" in sys.argv          # At Windows startup: start quietly without opening a window
    if "--restarting" in sys.argv:                    # Wait until the previous Zoe has fully closed
        for _ in range(40):
            if not already_running(url):
                break
            time.sleep(0.5)
    if MISSING_LOCATION:                              # Google Drive takes time to start; wait a bit
        print("ডেটা ফোল্ডার খুঁজছি:", MISSING_LOCATION)
        for _ in range(90):
            moved = None if os.path.isdir(MISSING_LOCATION) else find_moved_data(MISSING_LOCATION, 2.0)
            if moved:
                with open(LOCATION_FILE, "w", encoding="utf-8") as f:
                    f.write(moved)
            if os.path.isdir(MISSING_LOCATION) or moved:
                command = [sys.executable] + ([os.path.abspath(__file__)] if not FROZEN else []) + sys.argv[1:]
                subprocess.Popen(command)
                return
            time.sleep(1)
    if already_running(url):
        if not background:
            open_window(url)
        return

    if MISSING_LOCATION:
        notify("system", ("ডেটা ফোল্ডার পাওয়া যাচ্ছে না", "Data folder not found"),
               (f"{MISSING_LOCATION} পাওয়া যায়নি। Google Drive বা ড্রাইভটা চালু করে {name()} আবার খুলুন। "
                "আপাতত এই পিসির অস্থায়ী ডেটা দিয়ে চলছি।",
                f"{MISSING_LOCATION} is not available. Start Google Drive or connect the drive, then reopen {name()}. "
                "Using temporary data on this PC for now."))
    first_run_setup()
    if os.path.exists(DATA_FILE):
        seed_chat_examples()
        print(f"commands.csv থেকে শিখছি... {train()}টা উদাহরণ ✅")
    elif os.path.exists(MODEL_FILE):
        model = joblib.load(MODEL_FILE)
        print("⚠️ commands.csv পাইনি! তাই পুরনো my_model.joblib ব্যবহার করছি, নতুন কিছু শিখতে পারবো না।")
        print("   commands.csv ফাইলটা এই ফোল্ডারে রাখুন:", HERE)
    else:
        print("❌ commands.csv বা my_model.joblib কিছুই পাইনি:", HERE)
        return

    print("Gemini: চালু ✨" if gemini_key() else "Gemini: বন্ধ (সেটিংস থেকে API key দিন)")
    if gemini_key():
        refresh_models_in_background()
    threading.Thread(target=reminder_loop, daemon=True).start()   # Reminder watcher
    threading.Thread(target=schedule_loop, daemon=True).start()   # Scheduled tasks
    threading.Thread(target=wake_loop, daemon=True).start()       # "Hey Zoe"
    threading.Thread(target=colab_resume, daemon=True).start()    # Colab's remaining jobs
    threading.Thread(target=load_app_index, kwargs={"force": True}, daemon=True).start()   # List of the PC's apps
    threading.Thread(target=phone_loop, daemon=True).start()                                # 📱 Phone messages
    try:                                                  # Remove sentences an older version wrongly remembered from earlier conversation
        saved = read_json(REWRITES_FILE, {})
        good = {k: v for k, v in saved.items() if not added_words(k, v)}
        if good != saved:
            write_json(REWRITES_FILE, good)
    except Exception:
        log_error()
    threading.Thread(target=watch_shared_learning, daemon=True).start()   # Merge learning from other PCs
    threading.Thread(target=shared_sync_loop, daemon=True).start()        # Everyone's shared learning
    pending = read_pointer(JOIN_SHARED_FILE)
    if pending and not setting("shared_folder"):                           # Installed from a shared folder
        def join():
            try:
                connect_shared(pending)
                os.remove(JOIN_SHARED_FILE)
            except Exception:
                log_error()
        threading.Thread(target=join, daemon=True).start()
    threading.Thread(target=make_my_shortcuts, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)  # Each command in its own thread = parallel
    print(f"{name()} চালু: {url}")
    print("ডেটা ফোল্ডার:", HERE)
    if not background:
        threading.Timer(0.5, open_window, args=(url,)).start()

    if FROZEN or "--tray" in sys.argv:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        if run_tray(url):                      # Closing the tray icon closes the app too
            return
        print("(pystray নেই, তাই tray আইকন ছাড়াই চলছি)")
        while True:
            time.sleep(3600)
    print("এই কালো উইন্ডোটা বন্ধ করলে অ্যাসিস্ট্যান্টও বন্ধ হবে।")
    server.serve_forever()


if __name__ == "__main__":
    main()
