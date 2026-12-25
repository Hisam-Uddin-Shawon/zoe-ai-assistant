"""
Zoe Setup — installs or updates Zoe like any normal app.

  Zoe-Setup-x.y.z.exe            double-click: installs in a small window, opens Zoe at the end
  Zoe-Setup-x.y.z.exe --update   run by Zoe itself: closes the old one, installs the new one, reopens it
  Zoe-Setup-x.y.z.exe --silent   without any window

Installs per Windows user (no admin needed):
  app  → %LOCALAPPDATA%\\Programs\\Zoe
  data → %APPDATA%\\Zoe  (each Windows user has their own; never touched by updates)
build_zoe_windows.bat packs this file together with Zoe (zoe_app.zip), hub.json and version.txt.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile

APP = "Zoe"
PUBLISHER = "Hisam Uddin (Shawon)"
BUNDLE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
PAYLOAD = os.path.join(BUNDLE, "zoe_app.zip")
HUB_SOURCE = os.path.join(BUNDLE, "hub.json")
ON_WINDOWS = os.name == "nt"


def read_text(path, default=""):
    try:
        with open(path, encoding="utf-8-sig") as f:
            return f.read().strip()
    except OSError:
        return default


VERSION = read_text(os.path.join(BUNDLE, "version.txt"), "1.0.0")
LOCALAPPDATA = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
APPDATA = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Roaming")
INSTALL_DIR = os.environ.get("ZOE_INSTALL_DIR") or os.path.join(LOCALAPPDATA, "Programs", APP)
DATA_DIR = os.environ.get("ZOE_DATA") or os.path.join(APPDATA, APP)
EXE = os.path.join(INSTALL_DIR, "Zoe.exe")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Zoe"


def message(text, flags=0x40):
    if ON_WINDOWS:
        import ctypes
        return ctypes.windll.user32.MessageBoxW(0, text, "Zoe Setup", flags | 0x40000)
    print(text)
    return 1


# ---------------------------------------------------------------- steps
def stop_zoe():
    """Close this user's running Zoe (never touch another Windows user's Zoe)."""
    if not ON_WINDOWS:
        return
    subprocess.run(["taskkill", "/f", "/im", "Zoe.exe", "/fi", f"USERNAME eq {os.environ.get('USERNAME', '')}"],
                   creationflags=NO_WINDOW, capture_output=True)
    time.sleep(1.2)


def extract(progress):
    """Unpack the new Zoe into a side folder and then swap, so stopping halfway never breaks the old one."""
    fresh, old = INSTALL_DIR + ".new", INSTALL_DIR + ".old"
    for leftover in (fresh, old):
        shutil.rmtree(leftover, ignore_errors=True)
    os.makedirs(fresh)
    with zipfile.ZipFile(PAYLOAD) as archive:
        items = archive.infolist()
        total = sum(i.file_size for i in items) or 1
        done = 0
        for item in items:
            archive.extract(item, fresh)
            done += item.file_size
            progress(5 + 80 * done / total)
    if not os.path.exists(os.path.join(fresh, "Zoe.exe")) and ON_WINDOWS:
        raise RuntimeError("Zoe.exe was not found in the package")
    if os.path.exists(INSTALL_DIR):
        for attempt in range(20):                          # Keep trying until the old Zoe has fully closed
            try:
                os.replace(INSTALL_DIR, old)
                break
            except OSError:
                if attempt == 19:
                    raise RuntimeError("Zoe is still running. Close Zoe (tray icon → Quit) and run setup again.\n"
                                       "Zoe এখনো চালু আছে। Zoe বন্ধ করে (tray আইকন → বন্ধ) আবার setup চালান।")
                stop_zoe()
                time.sleep(0.5)
    os.replace(fresh, INSTALL_DIR)
    shutil.rmtree(old, ignore_errors=True)


def write_hub():
    """Put the hub address in the user's data folder: Zoe joins everyone's learning by itself."""
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        with open(HUB_SOURCE, encoding="utf-8") as f:
            hub = json.load(f)
    except (OSError, ValueError):
        return
    if hub.get("url"):
        with open(os.path.join(DATA_DIR, "hub.json"), "w", encoding="utf-8") as f:
            json.dump({"url": hub["url"]}, f)


def powershell(script, **env):
    if ON_WINDOWS:
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
                       env=dict(os.environ, **env), creationflags=NO_WINDOW, capture_output=True, timeout=60)


def make_shortcuts():
    """Zoe on the desktop and Start menu. If starting with Windows was on before, it points to the new Zoe too."""
    powershell(
        "$w = New-Object -ComObject WScript.Shell;"
        "$programs = Join-Path $env:APPDATA 'Microsoft\\Windows\\Start Menu\\Programs';"
        "foreach ($dir in @([Environment]::GetFolderPath('Desktop'), $programs)) {"
        "  $s = $w.CreateShortcut((Join-Path $dir 'Zoe.lnk')); $s.TargetPath = $env:ZOE_EXE;"
        "  $s.WorkingDirectory = $env:ZOE_DIR; $s.IconLocation = $env:ZOE_EXE + ',0';"
        "  $s.Description = 'Zoe - your personal assistant'; $s.Save() }"
        "$startup = Join-Path $programs 'Startup\\Zoe.lnk';"
        "if (Test-Path $startup) { $s = $w.CreateShortcut($startup); $s.TargetPath = $env:ZOE_EXE;"
        "  $s.Arguments = '--background'; $s.WorkingDirectory = $env:ZOE_DIR; $s.Save() }",
        ZOE_EXE=EXE, ZOE_DIR=INSTALL_DIR)
    old_common = os.path.join(os.environ.get("PUBLIC", r"C:\Users\Public"), "Desktop", "Zoe.lnk")
    try:                                                  # Shortcut on everyone's desktop made by the older method
        if os.path.exists(old_common):
            os.remove(old_common)
    except OSError:
        pass


def register_uninstall():
    """Zoe shows in Windows Settings → Apps, and can be uninstalled from there."""
    if not ON_WINDOWS:
        return
    import winreg
    size_kb = 0
    for root, _, files in os.walk(INSTALL_DIR):
        for name in files:
            try:
                size_kb += os.path.getsize(os.path.join(root, name)) // 1024
            except OSError:
                pass
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
        values = {"DisplayName": APP, "DisplayVersion": VERSION, "Publisher": PUBLISHER,
                  "DisplayIcon": EXE + ",0", "InstallLocation": INSTALL_DIR,
                  "UninstallString": f'"{EXE}" --uninstall', "QuietUninstallString": f'"{EXE}" --uninstall'}
        for name, value in values.items():
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)
        for name, value in {"NoModify": 1, "NoRepair": 1, "EstimatedSize": size_kb}.items():
            winreg.SetValueEx(key, name, 0, winreg.REG_DWORD, value)


def start_zoe():
    if ON_WINDOWS and os.path.exists(EXE):
        subprocess.Popen([EXE, "--restarting"], cwd=INSTALL_DIR, close_fds=True)


def install(progress=lambda pct: None, status=lambda text: None):
    status("Zoe বন্ধ করছি…  Closing Zoe…")
    stop_zoe()
    progress(5)
    status("ফাইল বসাচ্ছি…  Copying files…")
    extract(progress)
    status("শেষ করছি…  Finishing…")
    write_hub()
    make_shortcuts()
    progress(95)
    register_uninstall()
    progress(100)


# ---------------------------------------------------------------- window
def run_with_window(updating):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("Zoe Setup")
    root.resizable(False, False)
    root.configure(bg="#1C1836")
    width, height = 460, 230
    root.geometry(f"{width}x{height}+{(root.winfo_screenwidth() - width) // 2}+{(root.winfo_screenheight() - height) // 3}")
    try:
        root.iconbitmap(os.path.join(BUNDLE, "zoe.ico"))
    except Exception:
        pass
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("Zoe.Horizontal.TProgressbar", troughcolor="#241F42", background="#A99BFF",
                    bordercolor="#241F42", lightcolor="#A99BFF", darkcolor="#A99BFF")
    try:
        logo = tk.PhotoImage(file=os.path.join(BUNDLE, "zoe_logo.png")).subsample(8, 8)
        tk.Label(root, image=logo, bg="#1C1836").pack(pady=(18, 4))
    except Exception:
        tk.Label(root, text="Zoe", font=("Segoe UI", 22, "bold"), fg="#A99BFF", bg="#1C1836").pack(pady=(18, 4))
    heading = f"Zoe {VERSION} আপডেট হচ্ছে  ·  Updating" if updating else f"Zoe {VERSION} ইনস্টল হচ্ছে  ·  Installing"
    tk.Label(root, text=heading, font=("Nirmala UI", 13, "bold"), fg="#F4F1FF", bg="#1C1836").pack()
    note = tk.Label(root, text="", font=("Nirmala UI", 10), fg="#BDB5E8", bg="#1C1836")
    note.pack(pady=(4, 10))
    bar = ttk.Progressbar(root, style="Zoe.Horizontal.TProgressbar", length=380, maximum=100)
    bar.pack()
    outcome = {}

    def work():
        try:
            install(progress=lambda pct: root.after(0, bar.configure, {"value": pct}),
                    status=lambda text: root.after(0, note.configure, {"text": text}))
            outcome["ok"] = True
        except Exception as error:
            outcome["error"] = str(error)
        root.after(0, root.destroy)

    threading.Thread(target=work, daemon=True).start()
    root.protocol("WM_DELETE_WINDOW", lambda: None)        # Can't be closed halfway
    root.mainloop()
    return outcome


def main():
    updating = "--update" in sys.argv
    silent = "--silent" in sys.argv
    if not os.path.exists(PAYLOAD):
        message("Zoe-র ফাইল এই installer-এ নেই।\nThe Zoe files are missing from this installer.", 0x10)
        return 1
    if silent:
        try:
            install()
        except Exception as error:
            print(error)
            return 1
        start_zoe()
        return 0
    try:
        outcome = run_with_window(updating)
    except Exception:                                      # Without tkinter: no window
        try:
            install()
            outcome = {"ok": True}
        except Exception as error:
            outcome = {"error": str(error)}
    if outcome.get("ok"):
        start_zoe()
        if not updating:
            message("✅ Zoe ইনস্টল হয়েছে! ডেস্কটপ আর Start মেনুতে Zoe আছে।\n"
                    "সবার শেখা আর নতুন ভার্সন Zoe নিজে থেকেই পাবে।\n\n"
                    "Zoe is installed! You'll find it on the Desktop and in the Start menu.\n"
                    "It gets everyone's learning and new versions by itself.")
        return 0
    message("Zoe ইনস্টল হয়নি / Zoe could not be installed:\n\n" + outcome.get("error", ""), 0x10)
    return 1


if __name__ == "__main__":
    sys.exit(main())
