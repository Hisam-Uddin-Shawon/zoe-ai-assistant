<p align="center"><img src="zoe_logo.png" width="120" alt="Zoe logo"></p>

<h1 align="center">Zoe — Personal AI Desktop Assistant</h1>

<p align="center">A bilingual (Bangla / English / Banglish) AI assistant that understands natural commands and gets things done on a Windows PC — from the keyboard, by voice, or from a phone.</p>

<p align="center"><b>Built by Hisam Uddin (Shawon)</b></p>

---

## What it does

Type or say things the way you normally would:

| You say | Zoe does |
|---|---|
| `whatsapp e lord ke call dao` | Opens the WhatsApp chat, checks it's the right person, starts the call |
| `open vocabulary on word` | Finds `Vocabulary.docx` (even with typos) and opens it in Word |
| `open yt and play dandelions` | Plays the top YouTube result in the browser chosen for YouTube |
| `5 min por mone koriye dio pani khete` | Sets a reminder |
| `open settings and go to apps` | Opens Windows Settings → Apps |
| `turn on the screen recorder` | Starts a full-screen Snipping Tool recording |
| `colab e ML_LAB tarpor Lab project gpu diye run koro` | Queues both notebooks on Colab: GPU, one after the other |
| `das ke call dao` (on the phone) | Shows a one-tap call button on the phone |

## Features

- **Natural language in three styles:** Bangla, English and Banglish, with typos and mixed language.
- **Works offline:** a local intent classifier handles commands without internet and keeps learning from corrections.
- **Gemini integration:** conversation, multi-step plans and image understanding. When Gemini explains a command, Zoe remembers it so it works offline next time.
- **PC control:**
  - Opens or closes any installed app.
  - Opens files and new blank documents.
  - Opens Windows Settings pages.
  - Volume, brightness, Wi-Fi, Bluetooth, windows, clipboard, screenshots, screen recording and the camera.
- **Context awareness:** knows which app is in front, so *"open word and make the title bold"* happens inside Word.
- **Screen-vision agent:** reads the screen with Gemini, then clicks and types to finish tasks inside apps. It handles pop-ups along the way and stops before risky actions (passwords, payments, deleting).
- **WhatsApp:** chats, messages, and voice or video calls by contact name. The chat is verified on screen before anything is sent.
- **Browsers:** remembers which browser and Chrome profile each site should open in.
- **Google Colab automation:**
  - Notebook queues: the same account runs one after another; different accounts run in parallel.
  - GPU/CPU/TPU runtime selection and Drive-mount permission, driven through the Chrome DevTools Protocol.
- **Reminders, schedules, notes, personal facts, contacts** and a **"Hey Zoe"** wake word that is recognised offline.
- **Phone companion:** a web app (Add to Home screen) that controls the PC from anywhere and makes calls or WhatsApp messages on the phone. Messages are end-to-end encrypted.
- **Shared learning:** several users can teach Zoe together through a serverless hub. Personal data is never shared.
- **Windows installer** with auto-update and a first-run setup.

## How it works

```
Command (text / voice / phone)
        │
        ▼
 Rules ─ exact learned phrase / clear patterns (files, settings, camera, calls…) ─► action
        │
        ▼
 Local classifier: TF-IDF char n-grams + Logistic Regression
        │ confident                         │ unsure / long / conversation
        ▼                                   ▼
   Run action                    Gemini picks an action, a plan, or replies
                                            │
                                            ▼
                          Run it — learned only if it actually worked
```

| Part | Built with |
|---|---|
| Local model | scikit-learn, trained on user examples plus thousands of template-generated Bangla/English sentences |
| Desktop automation | Win32 APIs via `ctypes`, PowerShell, Pillow screen capture |
| Browser / Colab automation | Chrome DevTools Protocol, with its own minimal WebSocket client |
| UI | Single-page web UI served by Python's `http.server`, shown in an Edge app window |
| Hub and phone relay | Google Apps Script web app (`zoe_hub.gs`) |
| Phone encryption | HMAC-SHA256 key stream plus authentication tag, implemented in both Python and WebCrypto; the relay only sees ciphertext |
| Installer | PyInstaller (`zoe_setup.py`, `build_zoe_windows.bat`) |

## Project files

| File | Purpose |
|---|---|
| `app.py` | The assistant: model, actions, Gemini, UI, Colab, phone relay |
| `commands.csv` | Starter training examples |
| `zoe_hub.gs` | Online hub plus the phone web app (Google Apps Script) |
| `zoe_setup.py` | Windows installer |
| `build_zoe_windows.bat` | Builds the app and installer |
| `uninstall_zoe_windows.bat` | Removes Zoe |
| `zoe_logo.png`, `zoe.ico` | Logo and icon |

## Getting started

Requirements: Windows 10/11 and Python 3.11+.

```bash
pip install -r requirements.txt
python app.py
```

- **Installer:** run `build_zoe_windows.bat`. It produces `Zoe-Setup-<version>.exe`.
- **Gemini key:** on first start, Zoe asks for a free key from [Google AI Studio](https://aistudio.google.com/app/apikey). Without one, Zoe still works offline with what it has learned.
- **Phone and shared learning (optional):** deploy `zoe_hub.gs` as an Apps Script web app and paste its URL in Settings.

## Privacy

API keys, contacts, chats, notes and personal facts stay on the local PC. Shared learning only sends cleaned command examples: no names, numbers, links or message text. Phone messages are encrypted before they leave the device.

## License

[MIT](LICENSE) © 2026 Hisam Uddin (Shawon)
