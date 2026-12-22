# PyInstaller --windowed sets sys.stdout/sys.stderr to None on Windows.
# Some AI/model-download dependencies call .write() during initialization.
# Provide a quiet, file-backed sink BEFORE importing torch/Inworld or other
# libraries so their progress/logging code cannot crash with NoneType.write.
import sys
import os

class _QuietConsoleStream:
    encoding = "utf-8"
    errors = "replace"
    closed = False
    def write(self, value):
        try:
            return len(value) if value is not None else 0
        except Exception:
            return 0
    def flush(self):
        return None
    def isatty(self):
        return False
    def writable(self):
        return True
    def fileno(self):
        raise OSError("No console is attached to this windowed application")
    @property
    def buffer(self):
        return self
    def write_bytes(self, value):
        return len(value) if value is not None else 0

if sys.stdout is None:
    sys.stdout = _QuietConsoleStream()
if sys.stderr is None:
    sys.stderr = _QuietConsoleStream()

import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import sounddevice as sd
from PIL import Image, ImageTk, ImageFilter
from voice_isolation_engine import process_studio_voice, HAS_VOICE_ISOLATOR
from media_io import VIDEO_EXTS, load_any_media, save_clean_media
from media_io import prepare_for_isolator, restore_shape
from dsp_cleaner import clean_audio

try:
    import windnd
except Exception:
    windnd = None

BG = "#181c24"
PANEL = "#11141a"
GRID = (27, 34, 48)
CENTER = (44, 52, 68)
BG_RGB = (13, 17, 23)

PALETTES = {
    "before": {"peak": (255, 107, 94), "body": (255, 176, 152), "glow": (255, 80, 60)},
    "after": {"peak": (61, 220, 151), "body": (178, 255, 214), "glow": (40, 220, 140)},
}

def _db(v):
    return 20 * np.log10(max(float(v), 1e-9))

class WaveformCanvas(tk.Canvas):
    """Залитая волна: пиковый контур + RMS-тело, градиент, свечение, сетка секунд."""

    def __init__(self, master, height=85, bg=PANEL, **kwargs):
        super().__init__(master, height=height, bg=bg, highlightthickness=0, **kwargs)
        self.height = height
        self._photo = None
        self._playhead = None
        self._width = 700

    def set_playhead(self, frac):
        if self._playhead is None:
            return
        x = int(max(0.0, min(1.0, frac)) * self._width)
        self.coords(self._playhead, x, 0, x, self.height)
        self.tag_raise(self._playhead)

    def draw_waveform(self, audio, color="#38bdf8", label="", kind="after"):
        self.delete("all")
        self._playhead = None
        w = max(320, self.winfo_width())
        h = self.height
        self._width = w
        if audio is None or len(audio) == 0:
            self.create_text(w // 2, h // 2, text="Нет данных", fill="#8b95a5", font=("Segoe UI", 10))
            return
        mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
        mono = np.asarray(mono, dtype=np.float32)
        n = len(mono)
        peak = float(np.max(np.abs(mono))) or 1e-9
        rms = float(np.sqrt(np.mean(mono ** 2))) or 1e-9
        norm = mono / peak
        cols = w
        bounds = np.linspace(0, n, cols + 1).astype(np.int64)
        pk = np.zeros(cols, dtype=np.float32)
        rm = np.zeros(cols, dtype=np.float32)
        for i in range(cols):
            a, b = bounds[i], max(bounds[i] + 1, bounds[i + 1])
            seg = norm[a:b]
            pk[i] = np.max(np.abs(seg))
            rm[i] = np.sqrt(np.mean(seg ** 2))
        pal = PALETTES[kind]
        arr = np.empty((h, w, 3), dtype=np.float32)
        arr[:] = BG_RGB
        mid = h // 2
        amp = mid - 6
        rows = np.arange(h)
        t = np.abs(rows - mid) / max(1, amp)
        lut_peak = np.outer(0.30 + 0.45 * (1 - t), np.array(pal["peak"], dtype=np.float32))
        lut_body = np.outer(0.70 + 0.30 * (1 - t), np.array(pal["body"], dtype=np.float32))
        dur = n / 48000.0
        step_s = 1 if dur <= 12 else (2 if dur <= 30 else 5)
        for s in range(step_s, int(dur) + 1, step_s):
            x = int(s / dur * w)
            if 0 < x < w:
                arr[:, x] = GRID
        arr[mid] = CENTER
        for i in range(cols):
            p = int(pk[i] * amp)
            r = int(rm[i] * amp)
            y0, y1 = mid - p, mid + p + 1
            arr[y0:y1, i] = lut_peak[y0:y1]
            y0r, y1r = mid - r, mid + r + 1
            arr[y0r:y1r, i] = lut_body[y0r:y1r]
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        glow = img.filter(ImageFilter.GaussianBlur(1.8))
        g_arr = np.asarray(glow, dtype=np.float32)
        tint = np.array(pal["glow"], dtype=np.float32) / 255.0
        merged = np.clip(arr * 0.82 + g_arr * 0.38 * tint[None, None, :], 0, 255).astype(np.uint8)
        img = Image.fromarray(merged, "RGB")
        self._photo = ImageTk.PhotoImage(img)
        self.create_image(0, 0, image=self._photo, anchor="nw")
        stats = f"{label}   peak {_db(peak):.1f} dB · RMS {_db(rms):.1f} dB · {dur:.1f} s"
        self.create_text(8, 6, text=stats, fill="#c7d2e0", font=("Segoe UI", 8, "bold"), anchor="nw")
        self._playhead = self.create_line(0, 0, 0, h, fill="#ffffff", width=1, state="hidden")

class VoiceCleanerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("VOICE CLEANER — AI Voice Isolation")
        self.root.geometry("780x760")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        self.orig_path = None
        self.raw_audio = None
        self.clean_audio = None
        self.sr = 48000
        self.playing = False
        self.play_pos = 0
        self.listen_clean = True
        self.stream = None
        self._ph_job = None

        self._build_ui()
        self._show_engine_status()

    def _show_engine_status(self):
        if HAS_VOICE_ISOLATOR:
            status = "🧠 Inworld Voice Isolator v1 — AI изоляция речи"
            color = "#10b981"
        else:
            status = "⚠ AI-модуль не установлен"
            color = "#ef4444"
        self.engine_lbl.configure(text=status, fg=color)

    def _build_ui(self):
        tk.Label(self.root, text="VOICE", font=("Arial", 22, "bold"), bg=BG, fg="white").place(x=35, y=15)
        tk.Label(self.root, text="CLEANER", font=("Arial", 22, "bold"), bg=BG, fg="#e0523c").place(x=130, y=15)
        tk.Label(self.root, text="— AI Noise Remover", font=("Arial", 14), bg=BG, fg="#8b95a5").place(x=290, y=21)
        self.engine_lbl = tk.Label(self.root, text="Загрузка...", font=("Arial", 9), bg=BG, fg="#10b981")
        self.engine_lbl.place(x=35, y=48)

        box = tk.Frame(self.root, bg=PANEL, highlightbackground="#384152", highlightthickness=2)
        box.place(x=35, y=68, width=710, height=70)
        tk.Button(box, text="📁 Выбрать или перетащить аудио/видео файл", bg="#262c3a", fg="white",
                  activebackground="#e0523c", activeforeground="white", font=("Arial", 11, "bold"),
                  relief="flat", padx=20, pady=6, cursor="hand2", command=self.load_file
                  ).place(relx=0.5, rely=0.35, anchor="center")
        self.file_lbl = tk.Label(box, text="MP4, MOV, MKV, WAV, MP3, FLAC, OGG", bg=PANEL, fg="#8b95a5", font=("Arial", 9))
        self.file_lbl.place(relx=0.5, rely=0.78, anchor="center")

        wave_frame = tk.Frame(self.root, bg=BG)
        wave_frame.place(x=35, y=145, width=710, height=200)
        tk.Label(wave_frame, text="🔴 ДО обработки:", font=("Arial", 9, "bold"), bg=BG, fg="#f87171").pack(anchor="w", padx=5)
        self.wave_before = WaveformCanvas(wave_frame, height=85, bg=PANEL)
        self.wave_before.pack(fill="x", padx=5, pady=(0, 5))
        self.wave_before.draw_waveform(None, kind="before")
        tk.Label(wave_frame, text="🟢 ПОСЛЕ обработки:", font=("Arial", 9, "bold"), bg=BG, fg="#4ade80").pack(anchor="w", padx=5)
        self.wave_after = WaveformCanvas(wave_frame, height=85, bg=PANEL)
        self.wave_after.pack(fill="x", padx=5)
        self.wave_after.draw_waveform(None, kind="after")

        opts_frame = tk.Frame(self.root, bg=BG)
        opts_frame.place(x=35, y=352, width=710, height=200)
        self.vars = {k: tk.BooleanVar(value=v) for k, v in [
            ("denoise", True), ("strong_denoise", True)]}
        opts_ui = [
            ("denoise", "🧠 INWORLD AI — отделить голос от окружающих звуков"),
            ("strong_denoise", "💪 МАКСИМУМ — два прохода нейросети + глубокий кристальный ноль"),
        ]
        for key, text in opts_ui:
            tk.Checkbutton(opts_frame, text=text, variable=self.vars[key], bg=BG, fg="#e2e8f0",
                           selectcolor=PANEL, activebackground=BG, activeforeground="white",
                           font=("Arial", 10), anchor="w").pack(anchor="w", pady=1)

        btn_y = 560
        self.proc_btn = tk.Button(self.root, text="🚀 START PROCESSING", bg="#e0523c", fg="white",
                                  font=("Arial", 11, "bold"), relief="flat", cursor="hand2", command=self.run_process)
        self.proc_btn.place(x=35, y=btn_y, width=230, height=42)
        self.play_btn = tk.Button(self.root, text="▶ PLAY", bg="#262c3a", fg="white", font=("Arial", 10, "bold"),
                                  relief="flat", cursor="hand2", command=self.toggle_play)
        self.play_btn.place(x=280, y=btn_y, width=140, height=42)
        self.ab_btn = tk.Button(self.root, text="A/B: ПОСЛЕ", bg="#1e2430", fg="#38bdf8", font=("Arial", 9, "bold"),
                                relief="flat", cursor="hand2", command=self.toggle_ab)
        self.ab_btn.place(x=435, y=btn_y, width=100, height=42)
        tk.Button(self.root, text="💾 СОХРАНИТЬ", bg="#10b981", fg="white", font=("Arial", 10, "bold"),
                  relief="flat", cursor="hand2", command=self.save_file).place(x=550, y=btn_y, width=195, height=42)

        self.progress_lbl = tk.Label(self.root, text="", font=("Arial", 9), bg=BG, fg="#f59e0b")
        self.progress_lbl.place(x=35, y=610)
        self.status = tk.Label(self.root, text="Готов к работе (48 kHz Studio Quality)", bg=BG, fg="#8b95a5", font=("Arial", 9))
        self.status.place(x=35, y=633)

        if windnd:
            windnd.hook_dropfiles(self.root, func=self._on_drop)

    def _on_drop(self, files):
        if files:
            p = files[0].decode("mbcs", errors="ignore") if isinstance(files[0], bytes) else str(files[0])
            self.load_file(p)

    def load_file(self, p=None):
        if not p:
            p = filedialog.askopenfilename(filetypes=[
                ("Audio/Video", "*.mp4 *.mov *.mkv *.avi *.wav *.mp3 *.flac *.ogg *.m4a"), ("All", "*.*")])
        if not p:
            return
        self.stop_audio()
        self.status.configure(text="⏳ Декодирование в 48 kHz...")
        self.root.update()
        try:
            self.raw_audio, self.sr = load_any_media(p)
            self.orig_path = p
            self.clean_audio = None
            duration = len(self.raw_audio) / self.sr
            self.file_lbl.configure(text=f"✅ {os.path.basename(p)} ({duration:.1f} сек, {self.sr} Hz)")
            self.status.configure(text="Файл загружен. Нажми START PROCESSING.")
            self.progress_lbl.configure(text="")
            self.wave_before.draw_waveform(self.raw_audio, label="ДО", kind="before")
            self.wave_after.draw_waveform(None, kind="after")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть файл:\n{e}")
            self.status.configure(text="Ошибка загрузки.")

    def run_process(self):
        if self.raw_audio is None:
            messagebox.showwarning("Нет файла", "Сначала загрузи аудио/видео файл.")
            return
        self.stop_audio()
        self.proc_btn.configure(state="disabled", text="⏳ ОБРАБОТКА...")
        self.status.configure(text="🧠 AI изоляция голоса от всех фоновых звуков...")
        self.progress_lbl.configure(text="Первый запуск загружает модель AI. Это может занять время...")
        self.root.update()
        opts = {k: v.get() for k, v in self.vars.items()}
        threading.Thread(target=self._worker, args=(opts,), daemon=True).start()

    def _worker(self, opts):
        try:
            # 1. Подготовка входа: 48 кГц, моно, float32
            audio_prepared, sr_prepared = prepare_for_isolator(self.raw_audio, self.sr)

            # 2. AI-изоляция (1 проход; МАКСИМУМ = 2 прохода) + кристальный ноль
            cleaned = process_studio_voice(
                audio_prepared, sr_prepared, opts,
                progress_cb=lambda m: self.root.after(0, lambda: self.progress_lbl.configure(text=m)))

            # 3. Совместимая постобработка (passthrough, без дублирования)
            if opts.get("strong_denoise", True):
                cleaned = clean_audio(
                    cleaned, sr_prepared, opts,
                    progress_cb=lambda m: self.root.after(0, lambda: self.progress_lbl.configure(text=m)))

            # 4. Возврат к исходной форме (моно/стерео)
            cleaned = restore_shape(cleaned, self.raw_audio)

            self.clean_audio = cleaned
            self.listen_clean = True
            self.root.after(0, self._done)
        except Exception as err:
            self.root.after(0, lambda e=err: self._fail(e))

    def _done(self):
        self.proc_btn.configure(state="normal", text="🚀 START PROCESSING")
        self.ab_btn.configure(text="A/B: ПОСЛЕ", fg="#38bdf8")
        self.status.configure(text="✅ Готово! Нажми PLAY для проверки.")
        self.progress_lbl.configure(text="")
        self.wave_after.draw_waveform(self.clean_audio, label="ПОСЛЕ", kind="after")

    def _fail(self, err):
        self.proc_btn.configure(state="normal", text="🚀 START PROCESSING")
        self.status.configure(text=f"❌ Ошибка: {err}")
        self.progress_lbl.configure(text="")
        messagebox.showerror("Ошибка обработки", str(err))

    def toggle_ab(self):
        if self.clean_audio is None:
            return
        self.listen_clean = not self.listen_clean
        if self.listen_clean:
            self.ab_btn.configure(text="A/B: ПОСЛЕ", fg="#38bdf8")
        else:
            self.ab_btn.configure(text="A/B: ДО", fg="#f59e0b")

    def _audio_cb(self, outdata, frames, time_info, status):
        src = self.clean_audio if (self.listen_clean and self.clean_audio is not None) else self.raw_audio
        if not self.playing or src is None:
            outdata.fill(0)
            return
        total = len(src)
        rem, pos = frames, 0
        while rem > 0:
            take = min(rem, total - self.play_pos)
            if take <= 0:
                break
            seg = np.asarray(src[self.play_pos:self.play_pos + take], dtype=np.float32)
            # Приводим кусок к форме потока: моно -> столбец, каналы по числу outdata.
            if seg.ndim == 1:
                seg = seg[:, None]
            if seg.shape[1] == 1 and outdata.shape[1] > 1:
                seg = np.repeat(seg, outdata.shape[1], axis=1)
            elif seg.shape[1] > outdata.shape[1]:
                seg = seg[:, :outdata.shape[1]]
            outdata[pos:pos + take] = seg
            self.play_pos = (self.play_pos + take) % total
            pos += take
            rem -= take

    def _playhead_tick(self):
        if not self.playing:
            return
        src = self.clean_audio if (self.listen_clean and self.clean_audio is not None) else self.raw_audio
        if src is not None and len(src):
            frac = self.play_pos / len(src)
            self.wave_before.set_playhead(frac)
            self.wave_after.set_playhead(frac)
        self._ph_job = self.root.after(40, self._playhead_tick)

    def toggle_play(self):
        if self.raw_audio is None:
            return
        if self.playing:
            self.stop_audio()
        else:
            self.playing = True
            self.play_pos = 0
            self.play_btn.configure(text="■ STOP")
            channels = self.raw_audio.shape[1] if self.raw_audio.ndim == 2 else 1
            self.stream = sd.OutputStream(samplerate=self.sr, channels=channels,
                                          callback=self._audio_cb, blocksize=1024)
            self.stream.start()
            self._playhead_tick()

    def stop_audio(self):
        self.playing = False
        if self._ph_job is not None:
            try:
                self.root.after_cancel(self._ph_job)
            except Exception:
                pass
            self._ph_job = None
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.play_btn.configure(text="▶ PLAY")

    def save_file(self):
        if self.clean_audio is None:
            messagebox.showwarning("Нет данных", "Сначала обработай файл.")
            return
        is_vid = self.orig_path.lower().endswith(VIDEO_EXTS)
        def_ext = os.path.splitext(self.orig_path)[1] if is_vid else ".wav"
        types = ([("Видео с чистым звуком", f"*{def_ext}")] if is_vid else []) + [
            ("WAV 24-bit", "*.wav"), ("MP3 320kbps", "*.mp3"), ("FLAC Lossless", "*.flac")]
        p = filedialog.asksaveasfilename(defaultextension=def_ext, filetypes=types)
        if p:
            self.status.configure(text="💾 Сохранение файла...")
            self.root.update()
            try:
                save_clean_media(self.orig_path, p, self.clean_audio, self.sr)
                self.status.configure(text=f"✅ Сохранено: {os.path.basename(p)}")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось сохранить:\n{e}")
                self.status.configure(text="❌ Ошибка сохранения.")

if __name__ == "__main__":
    root = tk.Tk()
    app = VoiceCleanerApp(root)
    root.mainloop()
