import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import sounddevice as sd
from dsp_cleaner import process_studio_voice
from media_io import VIDEO_EXTS, load_any_media, save_clean_media

class VoiceCleanerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("VOICE CLEANER — Studio AI Audio Engineer")
        self.root.geometry("760x530")
        self.root.configure(bg="#181c24")
        self.root.resizable(False, False)

        self.orig_path = None
        self.raw_audio = None
        self.clean_audio = None
        self.sr = 44100
        self.playing = False
        self.play_pos = 0
        self.listen_clean = True
        self.stream = None
        self._build_ui()

    def _build_ui(self):
        tk.Label(self.root, text="Your ", font=("Arial", 20, "bold"), bg="#181c24", fg="white").place(x=35, y=22)
        tk.Label(self.root, text="Offline", font=("Arial", 20, "bold"), bg="#181c24", fg="#e0523c").place(x=110, y=22)
        tk.Label(self.root, text="sound engineer for videos", font=("Arial", 20, "bold"), bg="#181c24", fg="white").place(x=212, y=22)

        box = tk.Frame(self.root, bg="#11141a", highlightbackground="#384152", highlightthickness=2)
        box.place(x=35, y=75, width=690, height=110)

        self.drop_btn = tk.Button(box, text="Выбрать аудио или видео файл", bg="#262c3a", fg="white",
                                  activebackground="#e0523c", activeforeground="white", font=("Arial", 11, "bold"),
                                  relief="flat", padx=20, pady=8, cursor="hand2", command=self.load_file)
        self.drop_btn.place(relx=0.5, rely=0.38, anchor="center")

        self.file_lbl = tk.Label(box, text="Поддержка: MP4, MOV, MKV, WAV, MP3, FLAC", bg="#11141a", fg="#8b95a5", font=("Arial", 9))
        self.file_lbl.place(relx=0.5, rely=0.76, anchor="center")

        self.vars = {
            "wind_cut": tk.BooleanVar(value=True),
            "denoise": tk.BooleanVar(value=True),
            "strong_denoise": tk.BooleanVar(value=False),
            "remove_music": tk.BooleanVar(value=False),
            "deesser": tk.BooleanVar(value=True),
            "studio_eq": tk.BooleanVar(value=True),
            "leveler": tk.BooleanVar(value=True),
        }

        opts_ui = [
            ("wind_cut", "Срез ветра, топота и гула (High-Pass 95 Hz)"),
            ("denoise", "Voice Cleaner: удаление шума, шипения и эха"),
            ("strong_denoise", "Усиленное шумоподавление (для сильного ветра/улицы)"),
            ("remove_music", "Remove Music: подавление фоновой музыки"),
            ("deesser", "De-Esser: мягкое подавление свиста «с / ц»"),
            ("studio_eq", "Studio Mic EQ: окрас дорогого студийного микрофона"),
            ("leveler", "Adaptive Leveler (-16 LUFS): выравнивание громкости"),
        ]

        y_pos = 200
        for key, text in opts_ui:
            cb = tk.Checkbutton(self.root, text=text, variable=self.vars[key], bg="#181c24", fg="#e2e8f0",
                                selectcolor="#11141a", activebackground="#181c24", activeforeground="white",
                                font=("Arial", 10), anchor="w")
            cb.place(x=35, y=y_pos)
            y_pos += 30

        self.proc_btn = tk.Button(self.root, text="START PROCESSING", bg="#e0523c", fg="white",
                                  activebackground="#c53d28", font=("Arial", 11, "bold"), relief="flat",
                                  cursor="hand2", command=self.run_process)
        self.proc_btn.place(x=35, y=425, width=220, height=40)

        self.play_btn = tk.Button(self.root, text="▶ PLAY (Очищенный)", bg="#262c3a", fg="white",
                                  font=("Arial", 10, "bold"), relief="flat", cursor="hand2", command=self.toggle_play)
        self.play_btn.place(x=270, y=425, width=180, height=40)

        self.ab_btn = tk.Button(self.root, text="A/B: ПОСЛЕ", bg="#1e2430", fg="#38bdf8",
                                font=("Arial", 9, "bold"), relief="flat", cursor="hand2", command=self.toggle_ab)
        self.ab_btn.place(x=460, y=425, width=95, height=40)

        self.save_btn = tk.Button(self.root, text="СОХРАНИТЬ", bg="#10b981", fg="white",
                                  font=("Arial", 10, "bold"), relief="flat", cursor="hand2", command=self.save_file)
        self.save_btn.place(x=565, y=425, width=160, height=40)

        self.status = tk.Label(self.root, text="Готов к работе (100% офлайн).", bg="#181c24", fg="#8b95a5", font=("Arial", 9))
        self.status.place(x=35, y=482)

    def load_file(self):
        p = filedialog.askopenfilename(filetypes=[("Audio/Video", "*.mp4 *.mov *.mkv *.avi *.wav *.mp3 *.flac *.ogg *.m4a"), ("All", "*.*")])
        if not p:
            return
        self.stop_audio()
        self.status.configure(text="Загрузка и декодирование дорожки...")
        self.root.update()
        try:
            self.raw_audio, self.sr = load_any_media(p)
            self.orig_path = p
            self.clean_audio = None
            self.file_lbl.configure(text=f"Загружен: {os.path.basename(p)} ({len(self.raw_audio)/self.sr:.1f} сек)")
            self.status.configure(text="Файл загружен. Нажмите START PROCESSING.")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть файл:\n{e}")

    def run_process(self):
        if self.raw_audio is None:
            messagebox.showinfo("Нет файла", "Сначала выберите аудио или видео файл.")
            return
        self.stop_audio()
        self.proc_btn.configure(state="disabled", text="ОБРАБОТКА...")
        self.status.configure(text="Очистка шума, ветра и студийная эквализация...")
        opts = {k: v.get() for k, v in self.vars.items()}

        def worker():
            res = process_studio_voice(self.raw_audio, self.sr, opts)
            self.clean_audio = res
            self.listen_clean = True
            self.root.after(0, self._done_process)

        threading.Thread(target=worker, daemon=True).start()

    def _done_process(self):
        self.proc_btn.configure(state="normal", text="START PROCESSING")
        self.ab_btn.configure(text="A/B: ПОСЛЕ", fg="#38bdf8")
        self.status.configure(text="Готово! Нажмите PLAY для проверки или СОХРАНИТЬ.")

    def toggle_ab(self):
        self.listen_clean = not self.listen_clean
        self.ab_btn.configure(text="A/B: ПОСЛЕ" if self.listen_clean else "A/B: ДО",
                              fg="#38bdf8" if self.listen_clean else "#f59e0b")

    def _audio_cb(self, outdata, frames, time_info, status):
        src = self.clean_audio if (self.listen_clean and self.clean_audio is not None) else self.raw_audio
        if not self.playing or src is None:
            outdata.fill(0)
            return
        total = len(src)
        rem, pos = frames, 0
        while rem > 0:
            take = min(rem, total - self.play_pos)
            outdata[pos:pos + take] = src[self.play_pos:self.play_pos + take]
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
            self.play_btn.configure(text="■ STOP")
            self.stream = sd.OutputStream(samplerate=self.sr, channels=2, callback=self._audio_cb, blocksize=1024)
            self.stream.start()

    def stop_audio(self):
        self.playing = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.play_btn.configure(text="▶ PLAY (Очищенный)")

    def save_file(self):
        if self.clean_audio is None:
            messagebox.showwarning("Нет результата", "Сначала нажмите START PROCESSING.")
            return
        is_vid = self.orig_path.lower().endswith(VIDEO_EXTS)
        def_ext = os.path.splitext(self.orig_path)[1] if is_vid else ".wav"
        types = [("Видео с чистым звуком", f"*{def_ext}"), ("WAV 24-bit", "*.wav"), ("MP3 320kbps", "*.mp3")] if is_vid else [("WAV 24-bit", "*.wav"), ("MP3 320kbps", "*.mp3")]
        p = filedialog.asksaveasfilename(defaultextension=def_ext, filetypes=types)
        if not p:
            return
        self.status.configure(text="Сохранение файла...")
        self.root.update()
        save_clean_media(self.orig_path, p, self.clean_audio, self.sr)
        self.status.configure(text="Файл успешно сохранён!")
        messagebox.showinfo("Готово", "Файл сохранён с чистым студийным голосом!")

if __name__ == "__main__":
    root = tk.Tk()
    app = VoiceCleanerApp(root)
    root.mainloop()
