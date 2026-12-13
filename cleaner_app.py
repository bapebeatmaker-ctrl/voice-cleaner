import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

import sounddevice as sd
from dsp_cleaner import process_studio_voice, HAS_DEEPFILTER, HAS_NOISEREDUCE, HAS_RNN
from media_io import VIDEO_EXTS, load_any_media, save_clean_media

try:
    import windnd
except Exception:
    windnd = None


class VoiceCleanerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("VOICE CLEANER — AI Noise Remover")
        self.root.geometry("780x580")
        self.root.configure(bg="#181c24")
        self.root.resizable(False, False)
        
        self.orig_path = None
        self.raw_audio = None
        self.clean_audio = None
        self.sr = 48000
        self.playing = False
        self.play_pos = 0
        self.listen_clean = True
        self.stream = None
        
        self._build_ui()
        self._show_engine_status()
    
    def _show_engine_status(self):
        """Показывает какие движки доступны"""
        engines = []
        if HAS_DEEPFILTER:
            engines.append("DeepFilterNet ✓")
        if HAS_RNN:
            engines.append("RNNoise ✓")
        if HAS_NOISEREDUCE:
            engines.append("SpectralGate ✓")
        
        if engines:
            status = "Движки: " + " | ".join(engines)
        else:
            status = "⚠ Нет нейросетей! Установи: pip install deepfilternet noisereduce"
        
        self.engine_lbl.configure(text=status)
    
    def _build_ui(self):
        # Заголовок
        tk.Label(
            self.root, text="VOICE", font=("Arial", 22, "bold"),
            bg="#181c24", fg="white"
        ).place(x=35, y=18)
        
        tk.Label(
            self.root, text="CLEANER", font=("Arial", 22, "bold"),
            bg="#181c24", fg="#e0523c"
        ).place(x=130, y=18)
        
        tk.Label(
            self.root, text="— AI Noise Remover", font=("Arial", 14),
            bg="#181c24", fg="#8b95a5"
        ).place(x=290, y=24)
        
        # Статус движков
        self.engine_lbl = tk.Label(
            self.root, text="Загрузка...", font=("Arial", 9),
            bg="#181c24", fg="#10b981"
        )
        self.engine_lbl.place(x=35, y=52)
        
        # Зона загрузки файла
        box = tk.Frame(
            self.root, bg="#11141a",
            highlightbackground="#384152", highlightthickness=2
        )
        box.place(x=35, y=75, width=710, height=100)
        
        tk.Button(
            box,
            text="📁 Выбрать или перетащить аудио/видео файл",
            bg="#262c3a", fg="white",
            activebackground="#e0523c", activeforeground="white",
            font=("Arial", 11, "bold"),
            relief="flat", padx=20, pady=8, cursor="hand2",
            command=self.load_file
        ).place(relx=0.5, rely=0.35, anchor="center")
        
        self.file_lbl = tk.Label(
            box,
            text="MP4, MOV, MKV, WAV, MP3, FLAC, OGG",
            bg="#11141a", fg="#8b95a5", font=("Arial", 9)
        )
        self.file_lbl.place(relx=0.5, rely=0.75, anchor="center")
        
        # Опции обработки
        self.vars = {
            k: tk.BooleanVar(value=v) for k, v in [
                ("wind_cut", True),
                ("denoise", True),
                ("strong_denoise", False),
                ("remove_music", False),
                ("deesser", True),
                ("studio_eq", True),
                ("leveler", True),
            ]
        }
        
        opts_ui = [
            ("wind_cut", "🌬 High-Pass: удаление гула, ветра, топота"),
            ("denoise", "🧠 AI Denoise: нейросетевое удаление шума"),
            ("strong_denoise", "💪 Strong Mode: для сильного шума/улицы"),
            ("remove_music", "🎵 Remove Music: подавление фоновой музыки"),
            ("deesser", "🔇 De-Esser: смягчение свистящих «с/ц»"),
            ("studio_eq", "🎙 Studio EQ: окрас студийного микрофона"),
            ("leveler", "📊 Loudness -16 LUFS: выравнивание громкости"),
        ]
        
        for idx, (key, text) in enumerate(opts_ui):
            tk.Checkbutton(
                self.root, text=text, variable=self.vars[key],
                bg="#181c24", fg="#e2e8f0",
                selectcolor="#11141a",
                activebackground="#181c24", activeforeground="white",
                font=("Arial", 10), anchor="w"
            ).place(x=35, y=190 + idx * 28)
        
        # Кнопки управления
        btn_y = 400
        
        self.proc_btn = tk.Button(
            self.root, text="🚀 START PROCESSING",
            bg="#e0523c", fg="white",
            font=("Arial", 11, "bold"),
            relief="flat", cursor="hand2",
            command=self.run_process
        )
        self.proc_btn.place(x=35, y=btn_y, width=230, height=42)
        
        self.play_btn = tk.Button(
            self.root, text="▶ PLAY",
            bg="#262c3a", fg="white",
            font=("Arial", 10, "bold"),
            relief="flat", cursor="hand2",
            command=self.toggle_play
        )
        self.play_btn.place(x=280, y=btn_y, width=140, height=42)
        
        self.ab_btn = tk.Button(
            self.root, text="A/B: ПОСЛЕ",
            bg="#1e2430", fg="#38bdf8",
            font=("Arial", 9, "bold"),
            relief="flat", cursor="hand2",
            command=self.toggle_ab
        )
        self.ab_btn.place(x=435, y=btn_y, width=100, height=42)
        
        tk.Button(
            self.root, text="💾 СОХРАНИТЬ",
            bg="#10b981", fg="white",
            font=("Arial", 10, "bold"),
            relief="flat", cursor="hand2",
            command=self.save_file
        ).place(x=550, y=btn_y, width=195, height=42)
        
        # Прогресс-бар (текстовый)
        self.progress_lbl = tk.Label(
            self.root, text="", font=("Arial", 9),
            bg="#181c24", fg="#f59e0b"
        )
        self.progress_lbl.place(x=35, y=450)
        
        # Статус
        self.status = tk.Label(
            self.root,
            text="Готов к работе (48 kHz Studio Quality)",
            bg="#181c24", fg="#8b95a5", font=("Arial", 9)
        )
        self.status.place(x=35, y=475)
        
        # Drag & Drop
        if windnd:
            windnd.hook_dropfiles(self.root, func=self._on_drop)
    
    def _on_drop(self, files):
        if files:
            p = files[0].decode("mbcs", errors="ignore") if isinstance(files[0], bytes) else str(files[0])
            self.load_file(p)
    
    def load_file(self, p=None):
        if not p:
            p = filedialog.askopenfilename(
                filetypes=[
                    ("Audio/Video", "*.mp4 *.mov *.mkv *.avi *.wav *.mp3 *.flac *.ogg *.m4a"),
                    ("All", "*.*")
                ]
            )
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
            self.file_lbl.configure(
                text=f"✅ {os.path.basename(p)} ({duration:.1f} сек, {self.sr} Hz)"
            )
            self.status.configure(text="Файл загружен. Нажми START PROCESSING.")
            self.progress_lbl.configure(text="")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть файл:\n{e}")
            self.status.configure(text="Ошибка загрузки.")
    
    def run_process(self):
        if self.raw_audio is None:
            messagebox.showwarning("Нет файла", "Сначала загрузи аудио/видео файл.")
            return
        
        self.stop_audio()
        self.proc_btn.configure(state="disabled", text="⏳ ОБРАБОТКА...")
        self.status.configure(text="🧠 Нейросетевая очистка звука...")
        self.progress_lbl.configure(text="Это может занять время...")
        self.root.update()
        
        opts = {k: v.get() for k, v in self.vars.items()}
        threading.Thread(target=self._worker, args=(opts,), daemon=True).start()
    
    def _worker(self, opts):
        try:
            self.clean_audio = process_studio_voice(self.raw_audio, self.sr, opts)
            self.listen_clean = True
            self.root.after(0, self._done)
        except Exception as err:
            self.root.after(0, lambda e=err: self._fail(e))
    
    def _done(self):
        self.proc_btn.configure(state="normal", text="🚀 START PROCESSING")
        self.ab_btn.configure(text="A/B: ПОСЛЕ", fg="#38bdf8")
        self.status.configure(text="✅ Готово! Нажми PLAY для проверки.")
        self.progress_lbl.configure(text="")
    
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
        rem = frames
        pos = 0
        
        while rem > 0:
            take = min(rem, total - self.play_pos)
            if take <= 0:
                break
            outdata[pos:pos+take] = src[self.play_pos:self.play_pos+take]
            self.play_pos = (self.play_pos + take) % total
            pos += take
            rem -= take
    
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
            self.stream = sd.OutputStream(
                samplerate=self.sr,
                channels=channels,
                callback=self._audio_cb,
                blocksize=1024
            )
            self.stream.start()
    
    def stop_audio(self):
        self.playing = False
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
        
        if is_vid:
            types = [
                ("Видео с чистым звуком", f"*{def_ext}"),
                ("WAV 24-bit", "*.wav"),
                ("MP3 320kbps", "*.mp3"),
                ("FLAC Lossless", "*.flac")
            ]
        else:
            types = [
                ("WAV 24-bit", "*.wav"),
                ("MP3 320kbps", "*.mp3"),
                ("FLAC Lossless", "*.flac")
            ]
        
        p = filedialog.asksaveasfilename(
            defaultextension=def_ext,
            filetypes=types
        )
        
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
