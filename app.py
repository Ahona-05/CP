"""Speaker Identification and Pitch Analysis - the program window.

Start it with 2_START_APP.bat, or:  python app.py
"""
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from voice import audio as au
from voice import encoder, evaluate, history, pitch, speakers
from voice.analysis import LiveListener, analyze, pitch_line
from voice.config import RECORD_SECONDS, RESULTS_DIR, SAMPLE_RATE

COLORS = {"known": "#1B7F4B", "unsure": "#B26A00", "unknown": "#B3261E", "silent": "#5F6368"}
BLUE, ORANGE, GRAY = "#1F6FB2", "#D9822B", "#6B7280"
FILE_TYPES = [("Sound files", "*.wav *.flac *.ogg *.opus *.mp3"), ("All files", "*.*")]


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Speaker Identification and Pitch Analysis")
        self.geometry("1120x780")
        self.minsize(960, 680)
        self.identifier = speakers.Identifier()
        self.events = queue.Queue()        # background work -> window
        self.busy = False
        self.listening = False
        self.pitch_audio = None
        self.weak = []                     # recordings the last test found to be poor

        self.status = ctk.CTkLabel(self, text="", anchor="w", text_color=GRAY)
        self.status.pack(side="bottom", fill="x", padx=24, pady=(0, 8))
        self.tabs = ctk.CTkTabview(self, anchor="w")
        self.tabs.pack(fill="both", expand=True, padx=16, pady=(8, 4))
        self._build_identify(self.tabs.add("Identify"))
        self._build_register(self.tabs.add("Register"))
        self._build_pitch(self.tabs.add("Pitch"))
        self._build_results(self.tabs.add("Results"))
        self._build_history(self.tabs.add("History"))

        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(50, self._handle_events)
        self._work(self._prepare, self._ready)

    # --- background work: the window never freezes -------------------------
    def _work(self, task, done=None):
        """Run task() in a thread, then done(result) in the window."""
        if self.busy:
            self._say("Please wait, still working...")
            return False
        self.busy = True

        def run():
            try:
                result = task()
                self.events.put((self._finish, (done, result)))
            except Exception as exc:
                self.events.put((self._fail, (exc,)))
        threading.Thread(target=run, daemon=True).start()
        return True

    def _finish(self, done, result):
        self.busy = False
        if done:
            done(result)

    def _fail(self, exc):
        self.busy = False
        self.listening = False
        self.listen_button.configure(text="Start listening", fg_color=BLUE)
        self._say("Something went wrong.")
        messagebox.showerror("Problem", str(exc) or type(exc).__name__)

    def _handle_events(self):
        while not self.events.empty():
            action, arguments = self.events.get()
            action(*arguments)
        self.after(50, self._handle_events)

    def _say(self, text):
        self.status.configure(text=text)

    def _progress(self, text):
        self.events.put((self._say, (text,)))

    def _close(self):
        self.listening = False
        self.destroy()

    def _prepare(self):
        self._progress("Starting... loading the voice model.")
        encoder.embed(np.random.default_rng(0).normal(0, 0.1, SAMPLE_RATE).astype(np.float32))
        return self.identifier.refresh(self._progress)

    def _ready(self, count):
        self._refresh_people()
        self._say(f"Ready. {count} registered people." if count
                  else "Ready. Nobody is registered yet: start with the Register tab.")

    # --- Identify ----------------------------------------------------------
    def _build_identify(self, tab):
        buttons = ctk.CTkFrame(tab, fg_color="transparent")
        buttons.pack(fill="x", pady=(8, 6))
        self.listen_button = ctk.CTkButton(buttons, text="Start listening", height=48, width=220,
                                           fg_color=BLUE, font=ctk.CTkFont(size=17, weight="bold"),
                                           command=self._toggle_listening)
        self.listen_button.pack(side="left", padx=6)
        ctk.CTkButton(buttons, text="Use a sound file", height=48, width=170, fg_color=GRAY,
                      command=self._identify_file).pack(side="left", padx=6)

        top = ctk.CTkFrame(tab)
        top.pack(fill="x", padx=6, pady=6)
        top.grid_columnconfigure((0, 1), weight=1, uniform="half")
        answer = ctk.CTkFrame(top, fg_color="transparent")
        answer.grid(row=0, column=0, sticky="nsew", padx=20, pady=14)
        ctk.CTkLabel(answer, text="Speaker", text_color=GRAY).pack(anchor="w")
        self.answer = ctk.CTkLabel(answer, text="-", font=ctk.CTkFont(size=44, weight="bold"))
        self.answer.pack(anchor="w")
        self.answer_note = ctk.CTkLabel(answer, text="Press Start listening and talk normally.",
                                        text_color=GRAY)
        self.answer_note.pack(anchor="w")
        self.facts = ctk.CTkLabel(answer, text="", justify="left", font=ctk.CTkFont(size=15))
        self.facts.pack(anchor="w", pady=(10, 0))
        self.bars = ctk.CTkFrame(top, fg_color="transparent")
        self.bars.grid(row=0, column=1, sticky="nsew", padx=20, pady=14)
        self.identify_plot = Plot(tab, 2)

    def _toggle_listening(self):
        if self.listening:
            self.listening = False
            self.listen_button.configure(text="Stopping...")
            return
        self.listening = True            # before the thread starts: it runs while this is set
        if self._work(self._listen, self._stopped):
            self.listen_button.configure(text="Stop", fg_color=COLORS["unknown"])
        else:
            self.listening = False

    def _listen(self):
        microphone, listener = au.Microphone(), LiveListener(self.identifier)
        microphone.start()
        self._progress("Listening... speak for 2 seconds or more.")
        try:
            while self.listening:
                time.sleep(0.2)
                news = listener.step(microphone.take())
                if news:
                    self.events.put((self._show_result, (*news, "Microphone")))
        finally:
            microphone.stop()

    def _stopped(self, _):
        self.listening = False
        self.listen_button.configure(text="Start listening", fg_color=BLUE)
        self._say("Stopped listening.")

    def _identify_file(self):
        path = filedialog.askopenfilename(title="Choose a recording", filetypes=FILE_TYPES)
        if path and self._work(lambda: analyze(au.load(path), self.identifier),
                               lambda r: self._show_result(r, True, path.split("/")[-1])):
            self._say("Working...")

    def _show_result(self, result, finished, source):
        notes = {"known": "Registered person", "unsure": "Close, but not certain. Please speak a little longer.",
                 "unknown": "Not a registered person", "silent": "Not enough clear speech was heard."}
        self.answer.configure(text=result.speaker, text_color=COLORS[result.status])
        self.answer_note.configure(text=notes[result.status])
        f0 = "-" if result.median_f0 is None else f"{result.median_f0:.0f} Hz"
        self.facts.configure(text=f"Pitch (F0): {f0}\nGender estimate: {result.gender}\n"
                                  f"Speech heard: {result.speech_seconds:.1f} s\n"
                                  f"Time taken: {result.seconds_taken:.1f} s")
        self._show_bars(result)
        waves, pitch_axis = self.identify_plot.clear()
        draw_wave(waves, result.audio)
        draw_pitch(pitch_axis, [(result.f0, BLUE, "Pitch")])
        self.identify_plot.draw()
        if finished and result.status != "silent":
            history.add(result, source)
            self._refresh_history()
            self._say("Listening for the next sentence..." if self.listening else "Finished.")

    def _show_bars(self, result):
        for child in self.bars.winfo_children():
            child.destroy()
        if not result.scores:
            return
        ctk.CTkLabel(self.bars, text=f"Similarity to each registered person (needs "
                     f"{self.identifier.threshold:.2f})", text_color=GRAY).pack(anchor="w")
        for name, value in sorted(result.scores.items(), key=lambda x: -x[1])[:6]:
            row = ctk.CTkFrame(self.bars, fg_color="transparent")
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text=name, width=120, anchor="w").pack(side="left")
            ctk.CTkLabel(row, text=f"{value:.2f}", width=44).pack(side="right")
            good = value >= self.identifier.threshold
            bar = ctk.CTkProgressBar(row, height=12,
                                     fg_color="#E3E5E8",
                                     progress_color=COLORS["known"] if good else "#8A94A0")
            bar.set(min(max(value, 0), 1))
            bar.pack(side="left", fill="x", expand=True, padx=8)

    # --- Register ----------------------------------------------------------
    def _build_register(self, tab):
        ctk.CTkLabel(tab, text="1. Type the name.   2. Press Record.   3. Keep talking until it "
                     "stops. Say something different each time.\nMake 10 recordings per person, "
                     "and some of them on another day.", justify="left").pack(anchor="w", padx=10, pady=10)
        row = ctk.CTkFrame(tab, fg_color="transparent")
        row.pack(fill="x", padx=4)
        self.name = ctk.CTkEntry(row, placeholder_text="Name", width=260, height=44)
        self.name.pack(side="left", padx=6)
        ctk.CTkButton(row, text=f"Record {RECORD_SECONDS} seconds", height=44, width=190, fg_color=BLUE,
                      command=self._record).pack(side="left", padx=6)
        ctk.CTkButton(row, text="Add a sound file", height=44, width=150, fg_color=GRAY,
                      command=self._add_file).pack(side="left", padx=6)
        self.countdown = ctk.CTkLabel(tab, text="", font=ctk.CTkFont(size=26, weight="bold"))
        self.countdown.pack(pady=14)
        ctk.CTkLabel(tab, text="Registered people", font=ctk.CTkFont(size=17, weight="bold")
                     ).pack(anchor="w", padx=10)
        self.people = ctk.CTkTextbox(tab, font=ctk.CTkFont(size=15))
        self.people.pack(fill="both", expand=True, padx=8, pady=8)

    def _typed_name(self):
        name = self.name.get().strip()
        if not name:
            messagebox.showwarning("Name needed", "Please type the person's name first.")
        return name

    def _record(self):
        name = self._typed_name()
        if not name:
            return

        def task():
            microphone = au.Microphone()
            microphone.start()
            try:
                time.sleep(1.0)          # microphones need a moment to wake up
                microphone.take()
                for left in range(RECORD_SECONDS, 0, -1):
                    self.events.put((self._count, (f"Speak now...  {left}",)))
                    time.sleep(1)
                sound = microphone.take()
            finally:
                microphone.stop()
                self.events.put((self._count, ("",)))
            return self._store(name, au.to_standard(sound, SAMPLE_RATE))
        if self._work(task, self._stored):
            self._count("Get ready...")

    def _add_file(self):
        name = self._typed_name()
        path = name and filedialog.askopenfilename(title="Choose a recording", filetypes=FILE_TYPES)
        if path:
            self._work(lambda: self._store(name, au.load(path)), self._stored)

    def _count(self, text):
        self.countdown.configure(text=text, text_color=COLORS["unknown"])

    def _store(self, name, sound):
        """Save, then compare with the same person's earlier recordings."""
        path = speakers.add_recording(name, sound)
        prints = speakers.voiceprints_of(speakers.recordings(path.parent))
        earlier = [v for p, v in prints.items() if p != path]
        match = float(prints[path] @ speakers.centre(earlier)) if len(earlier) >= 2 and path in prints else None
        self.identifier.refresh(self._progress)
        return name, path, match

    def _stored(self, saved):
        name, path, match = saved
        if match is not None and match < 0.5 and messagebox.askyesno(
                "Check this recording", f"This recording does not sound much like {name}'s earlier ones "
                f"(similarity {match:.2f}).\n\nWas it noisy, or a different person?\n\n"
                "Yes = delete it and record again\nNo = keep it"):
            path.unlink()
            self._work(self.identifier.refresh, lambda _: self._refresh_people())
            self._say("Recording deleted. Please record again.")
            return
        self._refresh_people()
        self._say(f"Saved a recording for {name}.")

    def _refresh_people(self):
        people = speakers.list_people()
        lines = [f"{speakers.display_name(name)}:  {len(paths)} recordings"
                 + ("" if len(paths) >= 10 else f"   (add {10 - len(paths)} more)")
                 for _, name, paths in people]
        set_text(self.people, "\n".join(lines) or "Nobody yet.")

    # --- Pitch -------------------------------------------------------------
    def _build_pitch(self, tab):
        row = ctk.CTkFrame(tab, fg_color="transparent")
        row.pack(fill="x", pady=8)
        ctk.CTkButton(row, text="Choose a recording", height=42, fg_color=BLUE,
                      command=self._choose_pitch_file).pack(side="left", padx=6)
        ctk.CTkLabel(row, text="Add noise:").pack(side="left", padx=(20, 6))
        self.noise = ctk.CTkSegmentedButton(row, values=["None", "Light", "Medium", "Heavy"],
                                            command=lambda _: self._run_pitch())
        self.noise.set("None")
        self.noise.pack(side="left")
        self.pitch_text = ctk.CTkLabel(tab, text="Choose a recording to see its pitch. Then add noise to "
                                       "compare the old method (ACF) with our hybrid.", justify="left")
        self.pitch_text.pack(anchor="w", padx=10, pady=4)
        self.pitch_plot = Plot(tab, 2)

    def _choose_pitch_file(self):
        path = filedialog.askopenfilename(title="Choose a recording", filetypes=FILE_TYPES)
        if path:
            try:
                self.pitch_audio = au.normalize(au.load(path))
            except ValueError as exc:
                messagebox.showerror("Problem", str(exc))
                return
            self._run_pitch()

    def _run_pitch(self):
        if self.pitch_audio is None:
            return
        level = {"None": None, "Light": 10, "Medium": 5, "Heavy": 0}[self.noise.get()]
        clean = self.pitch_audio

        def task():
            truth, mask, snr = pitch_line(clean)
            if level is None:
                return clean, truth, None, None
            noisy = au.add_noise(clean, np.random.default_rng(1).normal(size=len(clean)), level)
            voiced = np.isfinite(truth)
            lines = [np.where(voiced, pitch.estimate(noisy, m)[:len(truth)], np.nan) for m in ("ACF", "Hybrid")]
            return noisy, truth, *lines
        if self._work(task, self._show_pitch):
            self._say("Working...")

    def _show_pitch(self, data):
        sound, truth, old, ours = data
        waves, axis = self.pitch_plot.clear()
        draw_wave(waves, sound)
        good = truth[np.isfinite(truth)]
        if not len(good):
            text = "No pitch found in this recording."
        elif old is None:
            text = (f"Median pitch {np.median(good):.0f} Hz     Lowest {np.percentile(good, 2):.0f} Hz"
                    f"     Highest {np.percentile(good, 98):.0f} Hz")
            draw_pitch(axis, [(truth, BLUE, "Hybrid (APS + CAMDF)")])
        else:
            wrong = [np.mean(np.abs(line[np.isfinite(truth)] / good - 1) > 0.1) for line in (old, ours)]
            text = (f"Wrong pitch in noise:   ACF {wrong[0]:.1%}     Our hybrid {wrong[1]:.1%}"
                    "     (compared with our result on the clean sound)")
            draw_pitch(axis, [(old, ORANGE, "ACF in noise"), (ours, BLUE, "Hybrid in noise")])
        self.pitch_text.configure(text=text)
        self.pitch_plot.draw()
        self._say("Finished.")

    # --- Results -----------------------------------------------------------
    def _build_results(self, tab):
        row = ctk.CTkFrame(tab, fg_color="transparent")
        row.pack(fill="x", pady=8)
        ctk.CTkButton(row, text="Test the system now", height=42, fg_color=BLUE,
                      command=self._evaluate).pack(side="left", padx=6)
        ctk.CTkButton(row, text="Remove weak recordings", height=42, fg_color=GRAY,
                      command=self._remove_weak).pack(side="left", padx=6)
        self.which = ctk.CTkSegmentedButton(row, values=["Speakers", "Pitch methods"],
                                            command=lambda _: self._show_chart())
        self.which.set("Speakers")
        self.which.pack(side="left", padx=20)
        body = ctk.CTkFrame(tab, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure((0, 1), weight=1, uniform="half")
        body.grid_rowconfigure(0, weight=1)
        self.report = ctk.CTkTextbox(body, font=ctk.CTkFont(family="Consolas", size=12), wrap="none")
        self.report.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self.chart = ctk.CTkLabel(body, text="")
        self.chart.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
        self._show_chart()

    def _remove_weak(self):
        if not self.weak:
            messagebox.showinfo("Weak recordings", "None found. Press 'Test the system now' first, "
                                "or everything is already good.")
            return
        people = sorted({f"{t.truth} ({sum(w.truth == t.truth for w in self.weak)})" for t in self.weak})
        if not messagebox.askyesno("Remove weak recordings?", "These people have recordings that hurt the "
                                   f"results:\n\n{', '.join(people)}\n\nThey are moved to the folder "
                                   "data/removed_recordings, not deleted. Record new ones afterwards."):
            return
        for trial in self.weak:
            speakers.set_aside(trial.path)
        self.weak = []
        self._work(self.identifier.refresh, lambda _: self._refresh_people())
        self._say("Removed. Now record new ones in the Register tab, then test again.")

    def _evaluate(self):
        def task():
            self.weak = evaluate.run(self._progress)[1]
            self.identifier.refresh()

        def done(_):
            self.which.set("Speakers")
            self._show_chart()
            self._say(f"Finished. The files are saved in {RESULTS_DIR}")
        if self._work(task, done):
            self._say("Testing...")

    def _show_chart(self):
        from PIL import Image
        text, image = {"Speakers": ("speaker_results.txt", "confusion_matrix.png"),
                       "Pitch methods": ("pitch_results.txt", "pitch_comparison.png")}[self.which.get()]
        report = RESULTS_DIR / text
        set_text(self.report, report.read_text(encoding="utf-8") if report.exists()
                 else "No results yet. Press 'Test the system now'.")
        if (RESULTS_DIR / image).exists():
            with Image.open(RESULTS_DIR / image) as opened:
                picture = opened.copy()
            size = (500, int(500 * picture.height / picture.width))
            self.picture = ctk.CTkImage(picture, size=size)
            self.chart.configure(image=self.picture)

    # --- History -----------------------------------------------------------
    def _build_history(self, tab):
        self.history = ctk.CTkTextbox(tab, font=ctk.CTkFont(family="Consolas", size=13), wrap="none")
        self.history.pack(fill="both", expand=True, padx=6, pady=8)
        self._refresh_history()

    def _refresh_history(self):
        lines = [f"{'Time':<21}{'Speaker':<18}{'Score':<8}{'Gender':<21}{'Pitch':<9}{'Took':<8}Source"]
        for when, who, score, gender, f0, seconds, source in history.latest():
            lines.append(f"{when:<21}{who:<18}{score:<8.2f}{gender:<21}"
                         f"{'-' if f0 is None else f'{f0:.0f} Hz':<9}{f'{seconds:.1f} s':<8}{source}")
        set_text(self.history, "\n".join(lines))


class Plot:
    """A matplotlib picture inside the window."""

    def __init__(self, parent, rows):
        self.rows = rows
        self.figure = Figure(figsize=(9, 3.6), dpi=95, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=6)

    def clear(self):
        self.figure.clear()
        return self.figure.subplots(self.rows, 1, sharex=True)

    def draw(self):
        self.canvas.draw_idle()


def draw_wave(axis, sound):
    axis.plot(np.arange(len(sound)) / SAMPLE_RATE, sound, color="#8A94A0", linewidth=0.5)
    axis.set_ylabel("Sound")
    axis.set_yticks([])


def draw_pitch(axis, lines):
    for values, color, label in lines:
        axis.plot(np.arange(len(values)) * 0.01, values, ".", color=color, markersize=3.5, label=label)
    axis.set_ylim(50, 460)
    axis.set_ylabel("Pitch (Hz)")
    axis.set_xlabel("Seconds")
    axis.grid(alpha=0.25)
    axis.legend(loc="upper right", fontsize=8, markerscale=2)


def set_text(box, text):
    box.configure(state="normal")
    box.delete("1.0", tk.END)
    box.insert("1.0", text)
    box.configure(state="disabled")


if __name__ == "__main__":
    ctk.set_appearance_mode("light")
    App().mainloop()
