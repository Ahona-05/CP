"""Speaker Identification and Voice Analysis - the program window.

Start it with 2_START_APP.bat, or:  python app.py
"""
import csv
import os
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from voice import audio as au
from voice import emotion, encoder, evaluate, history, pitch, speakers
from voice.analysis import LiveListener, analyze, pitch_line
from voice.config import RECORD_SECONDS, RESULTS_DIR, SAMPLE_RATE

# One place for every colour of the window.
NAVY, NAVY_LIGHT = "#14213D", "#24365E"
PAGE, CARD, LINE = "#F3F5F9", "#FFFFFF", "#E1E6EE"
INK, SOFT = "#1B2433", "#64708A"
BLUE, BLUE_DARK, ORANGE = "#2563EB", "#1D4FC4", "#D97706"
GREEN, AMBER, RED = "#15803D", "#B45309", "#C62828"
STATUS_COLOR = {"known": GREEN, "unsure": AMBER, "unknown": RED, "silent": SOFT}
STATUS_TEXT = {"known": "Registered person",
               "unsure": "Close, but not certain. Please speak a little longer.",
               "unknown": "This person is not registered",
               "silent": "Not enough clear speech was heard. Please try again."}
FILE_TYPES = [("Sound files", "*.wav *.flac *.ogg *.opus *.mp3"), ("All files", "*.*")]
CHOICE = dict(fg_color="#E3E8F1", unselected_color="#E3E8F1", unselected_hover_color="#D3DBE9",
              selected_color="#AFC8FF", selected_hover_color="#AFC8FF", text_color=INK,
              text_color_disabled="#8A95A9")
PAGES = ["Identify", "Register", "Pitch", "Results", "History"]


def font(size=14, bold=False):
    return ctk.CTkFont(size=size, weight="bold" if bold else "normal")


def label(parent, text="", size=14, color=INK, bold=False, **more):
    return ctk.CTkLabel(parent, text=text, font=font(size, bold), text_color=color, **more)


def card(parent, **more):
    return ctk.CTkFrame(parent, fg_color=CARD, border_color=LINE, border_width=1,
                        corner_radius=12, **more)


class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=PAGE)
        self.title("Voice Analysis System")
        self.geometry("1180x780")
        self.minsize(1080, 700)
        self.identifier = speakers.Identifier()
        self.events = queue.Queue()        # background work -> window
        self.busy = False
        self.listening = False
        self.sound_level = 0.0
        self.pitch_audio = None
        self.weak = []                     # recordings the last test found to be poor
        self.work_buttons = []             # switched off while something is running

        self._build_sidebar()
        self.area = ctk.CTkFrame(self, fg_color="transparent")
        self.area.pack(side="left", fill="both", expand=True, padx=22, pady=(16, 14))
        self.pages = {}
        for name in PAGES:
            page = ctk.CTkFrame(self.area, fg_color="transparent")
            self.pages[name] = page
            getattr(self, f"_build_{name.lower()}")(page)
        self.show_page("Identify")

        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(50, self._handle_events)
        self._work(self._prepare, self._ready)

    # --- frame of the window -----------------------------------------------
    def _build_sidebar(self):
        side = ctk.CTkFrame(self, fg_color=NAVY, corner_radius=0, width=210)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        label(side, "Voice Analysis", 21, "white", True).pack(anchor="w", padx=20, pady=(26, 0))
        label(side, "Who is speaking, and how", 12, "#A9B6D3").pack(anchor="w", padx=20, pady=(0, 22))
        self.menu = {}
        for name in PAGES:
            button = ctk.CTkButton(side, text=name, anchor="w", height=42, corner_radius=8,
                                   fg_color="transparent", hover_color=NAVY_LIGHT, font=font(15),
                                   text_color="white", command=lambda n=name: self.show_page(n))
            button.pack(fill="x", padx=12, pady=3)
            self.menu[name] = button
        self.status = label(side, "", 12, "#D5DDEF", wraplength=172, justify="left", anchor="w")
        self.status.pack(side="bottom", fill="x", padx=18, pady=(0, 20))
        self.working = ctk.CTkProgressBar(side, mode="indeterminate", height=5, fg_color=NAVY_LIGHT,
                                          progress_color="#7DA2FF")

    def show_page(self, name):
        for other, page in self.pages.items():
            page.pack_forget()
            self.menu[other].configure(fg_color=BLUE if other == name else "transparent")
        self.pages[name].pack(fill="both", expand=True)

    def _title(self, page, text, help_text):
        label(page, text, 25, bold=True).pack(anchor="w")
        label(page, help_text, 13, SOFT, justify="left").pack(anchor="w", pady=(0, 12))

    def _button(self, parent, text, command, main=False, width=150, needs_idle=True):
        style = dict(fg_color=BLUE, hover_color=BLUE_DARK, text_color="white") if main else dict(
            fg_color=CARD, hover_color="#E8EDF7", text_color=INK, border_width=1, border_color="#C3CCDB")
        button = ctk.CTkButton(parent, text=text, command=command, height=42, width=width,
                               corner_radius=8, font=font(14, main),
                               text_color_disabled="#B9CCF8" if main else "#9AA5B8", **style)
        if needs_idle:
            self.work_buttons.append(button)
        return button

    # --- background work: the window never freezes -------------------------
    def _work(self, task, done=None):
        """Run task() in a thread, then done(result) in the window."""
        if self.busy:
            return False
        self._set_busy(True)

        def run():
            try:
                result = task()
                self.events.put((self._finish, (done, result)))
            except Exception as exc:
                self.events.put((self._fail, (exc,)))
        threading.Thread(target=run, daemon=True).start()
        return True

    def _set_busy(self, busy):
        self.busy = busy
        for button in self.work_buttons:
            button.configure(state="disabled" if busy else "normal")
        if not self.listening:               # while listening it is the Stop button
            self.listen_button.configure(state="disabled" if busy else "normal")
        if busy:
            self.working.pack(side="bottom", fill="x", padx=18, pady=(0, 10))
            self.working.start()
        else:
            self.working.stop()
            self.working.pack_forget()

    def _finish(self, done, result):
        self._set_busy(False)
        if done:
            done(result)

    def _fail(self, exc):
        self._set_busy(False)
        self._stopped(None)
        self._say("Something went wrong. Please try again.")
        messagebox.showerror("Problem", str(exc) or type(exc).__name__)

    def _handle_events(self):
        while not self.events.empty():
            action, arguments = self.events.get()
            action(*arguments)
        for meter in (self.live_meter, self.record_meter):
            meter.set(self.sound_level)
        self.after(50, self._handle_events)

    def _hear(self, block):
        """Move the sound meters."""
        if len(block):
            db = 20 * np.log10(np.sqrt(np.mean(block**2)) + 1e-6)
            self.sound_level = float(np.clip((db + 65) / 50, 0, 1))
        return block

    def _say(self, text):
        self.status.configure(text=text)

    def _progress(self, text):
        self.events.put((self._say, (text,)))

    def _close(self):
        self.listening = False
        self.destroy()

    def _prepare(self):
        self._progress("Starting. Loading the voice models...")
        encoder.embed(np.random.default_rng(0).normal(0, 0.1, SAMPLE_RATE).astype(np.float32))
        try:
            emotion.load(self._progress)
        except OSError:              # no internet for the first download
            self.events.put((messagebox.showwarning, (
                "Emotion is switched off", "The emotion model could not be downloaded. Everything else works.\n\n"
                "Connect to the internet, close the app and start it again.")))
        return self.identifier.refresh(self._progress)

    def _ready(self, count):
        self._refresh_people()
        self._say(f"Ready. {count} registered people." if count
                  else "Ready. Nobody is registered yet. Open Register first.")

    # --- Identify ----------------------------------------------------------
    def _build_identify(self, page):
        self._title(page, "Who is speaking?", "Press Start listening and talk normally for 4 to 5 seconds.")
        row = ctk.CTkFrame(page, fg_color="transparent")
        row.pack(fill="x", pady=(0, 12))
        self.listen_button = self._button(row, "Start listening", self._toggle_listening, True, 180, False)
        self.listen_button.pack(side="left")
        self._button(row, "Use a sound file", self._identify_file).pack(side="left", padx=10)
        self.live_meter = self._meter(row)

        top = ctk.CTkFrame(page, fg_color="transparent")
        top.pack(fill="x")
        top.grid_columnconfigure((0, 1), weight=1, uniform="half")
        who = card(top)
        who.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        label(who, "SPEAKER", 12, SOFT, True).pack(anchor="w", padx=20, pady=(14, 0))
        self.answer = label(who, "\u2013", 42, bold=True)
        self.answer.pack(anchor="w", padx=20)
        self.answer_note = label(who, "Waiting for a voice", 13, SOFT)
        self.answer_note.pack(anchor="w", padx=20, pady=(0, 14))
        match = card(top)
        match.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.match_title = label(match, "MATCH WITH REGISTERED PEOPLE", 12, SOFT, True)
        self.match_title.pack(anchor="w", padx=20, pady=(14, 4))
        self.bars = ctk.CTkFrame(match, fg_color="transparent", height=90)
        self.bars.pack(fill="both", expand=True, padx=20, pady=(0, 12))

        facts = ctk.CTkFrame(page, fg_color="transparent")
        facts.pack(fill="x", pady=12)
        self.facts = {}
        for i, name in enumerate(["Emotion", "Gender", "Pitch (F0)", "Time taken"]):
            facts.grid_columnconfigure(i, weight=1, uniform="fact")
            tile = card(facts)
            tile.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0 if i == 3 else 6))
            label(tile, name.upper(), 12, SOFT, True).pack(anchor="w", padx=18, pady=(10, 0))
            value = label(tile, "\u2013", 22, bold=True)
            value.pack(anchor="w", padx=18)
            note = label(tile, "", 12, SOFT)
            note.pack(anchor="w", padx=18, pady=(0, 9))
            self.facts[name] = (value, note)
        self.identify_plot = Plot(page)

    def _meter(self, row):
        label(row, "Microphone", 12, SOFT).pack(side="left", padx=(16, 8))
        meter = ctk.CTkProgressBar(row, width=170, height=10, fg_color=LINE, progress_color=GREEN)
        meter.set(0)
        meter.pack(side="left")
        return meter

    def _toggle_listening(self):
        if self.listening:
            self.listening = False
            self.listen_button.configure(text="Stopping...", state="disabled")
            return
        self.listening = True            # before the thread starts: it runs while this is set
        if self._work(self._listen, self._stopped):
            self.listen_button.configure(text="Stop", fg_color=RED, hover_color="#9F1F1F")
        else:
            self.listening = False
            self._say("Please wait a moment, still working...")

    def _listen(self):
        microphone, listener = au.Microphone(), LiveListener(self.identifier)
        microphone.start()
        self._progress("Listening. Please speak.")
        try:
            while self.listening:
                time.sleep(0.15)
                news = listener.step(self._hear(microphone.take()))
                if news:
                    self.events.put((self._show_result, (*news, "Microphone")))
        finally:
            microphone.stop()
            self.sound_level = 0.0

    def _stopped(self, _):
        self.listening = False
        self.sound_level = 0.0
        self.listen_button.configure(text="Start listening", state="normal", fg_color=BLUE,
                                     hover_color=BLUE_DARK)
        self._say("Stopped listening.")

    def _identify_file(self):
        path = filedialog.askopenfilename(title="Choose a recording", filetypes=FILE_TYPES)
        if path and self._work(lambda: analyze(au.load(path), self.identifier),
                               lambda r: self._show_result(r, True, Path(path).name)):
            self._say("Analysing the file...")

    def _show_result(self, result, finished, source):
        self.answer.configure(text=result.speaker, text_color=STATUS_COLOR[result.status])
        self.answer_note.configure(text=STATUS_TEXT[result.status])
        spoken = f"{result.speech_seconds:.1f} s of speech"
        mood = "" if not result.emotion_scores else f"{max(result.emotion_scores.values()):.0%} sure"
        values = {"Emotion": (result.emotion, mood),
                  "Gender": (result.gender, "Estimated from pitch"),
                  "Pitch (F0)": ("\u2013" if result.median_f0 is None else f"{result.median_f0:.0f} Hz", "Middle value"),
                  "Time taken": (f"{result.seconds_taken:.1f} s", spoken)}
        for name, (value, note) in values.items():
            self.facts[name][0].configure(text=value)
            self.facts[name][1].configure(text=note)
        self._show_bars(result)
        waves, line = self.identify_plot.clear()
        draw_wave(waves, result.audio)
        draw_pitch(line, [(result.f0, BLUE, None)])
        self.identify_plot.draw()
        if finished and result.status != "silent":
            history.add(result, source)
            self._refresh_history()
        if finished:
            self._say("Listening for the next person..." if self.listening else "Finished.")

    def _show_bars(self, result):
        for child in self.bars.winfo_children():
            child.destroy()
        need = self.identifier.threshold
        self.match_title.configure(text=f"MATCH WITH REGISTERED PEOPLE  (needs {need:.2f})")
        for name, value in sorted(result.scores.items(), key=lambda x: -x[1])[:4]:
            row = ctk.CTkFrame(self.bars, fg_color="transparent")
            row.pack(fill="x")
            label(row, name, 13, width=110, anchor="w").pack(side="left")
            label(row, f"{value:.2f}", 13, width=40).pack(side="right")
            bar = ctk.CTkProgressBar(row, height=9, fg_color=LINE,
                                     progress_color=GREEN if value >= need else "#94A0B4")
            bar.set(min(max(value, 0), 1))
            bar.pack(side="left", fill="x", expand=True, padx=8)

    # --- Register ----------------------------------------------------------
    def _build_register(self, page):
        self._title(page, "Register voices", "Type the name, press Record, and keep talking until it stops. "
                    "Say something different each time.\nMake 10 recordings per person, some on another day.")
        box = card(page)
        box.pack(fill="x")
        self.kind = ctk.CTkSegmentedButton(box, values=["Registered person", "Stranger (test only)"],
                                           height=34, **CHOICE,
                                           font=font(13), command=self._kind_changed)
        self.kind.set("Registered person")
        self.kind.pack(anchor="w", padx=18, pady=(16, 4))
        self.kind_note = label(box, "The app will learn this voice and say the name.", 12, SOFT)
        self.kind_note.pack(anchor="w", padx=18)
        row = ctk.CTkFrame(box, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=(8, 16))
        self.name = ctk.CTkEntry(row, placeholder_text="Name", width=220, height=42, font=font(15),
                                 fg_color=CARD, border_color="#C3CCDB", border_width=1, text_color=INK)
        self.name.pack(side="left")
        self._button(row, f"Record {RECORD_SECONDS} seconds", self._record, True, 170).pack(side="left", padx=10)
        self._button(row, "Add a sound file", self._add_file).pack(side="left")
        self.record_meter = self._meter(row)
        self.countdown = label(page, "", 26, RED, True)
        self.countdown.pack(pady=10)
        label(page, "Saved voices", 16, bold=True).pack(anchor="w")
        self.people = ctk.CTkScrollableFrame(page, fg_color=CARD, border_color=LINE, border_width=1,
                                             corner_radius=12)
        self.people.pack(fill="both", expand=True, pady=(6, 0))

    def _kind_changed(self, kind):
        self.kind_note.configure(text="The app will learn this voice and say the name." if kind.startswith("Reg")
                                 else "The app will NOT learn this voice. It is only used to test 'Unknown'.")

    def _typed_name(self):
        name = self.name.get().strip()
        if not name:
            messagebox.showwarning("Name needed", "Please type the person's name first.")
        return name

    def _record(self):
        name, stranger = self._typed_name(), self.kind.get().startswith("Str")
        if not name:
            return

        def task():
            microphone = au.Microphone()
            microphone.start()
            try:
                time.sleep(1.0)          # microphones need a moment to wake up
                microphone.take()
                blocks, end = [], time.monotonic() + RECORD_SECONDS
                while (left := end - time.monotonic()) > 0:
                    self.events.put((self._count, (f"Speak now   {int(np.ceil(left))}",)))
                    time.sleep(0.1)
                    blocks.append(self._hear(microphone.take()))
            finally:
                microphone.stop()
                self.sound_level = 0.0
                self.events.put((self._count, ("",)))
            return self._store(name, au.to_standard(np.concatenate(blocks), SAMPLE_RATE), stranger)
        if self._work(task, self._stored):
            self._count("Get ready...")
            self._say("Recording...")

    def _add_file(self):
        name, stranger = self._typed_name(), self.kind.get().startswith("Str")
        path = name and filedialog.askopenfilename(title="Choose a recording", filetypes=FILE_TYPES)
        if path:
            self._say("Checking the recording...")
            self._work(lambda: self._store(name, au.load(path), stranger), self._stored)

    def _count(self, text):
        self.countdown.configure(text=text)

    def _store(self, name, sound, stranger):
        """Save, then compare with the same person's earlier recordings."""
        if stranger:
            return name, speakers.add_stranger(name, sound), None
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
                f"(match {match:.2f}).\n\nWas it noisy, or a different person?\n\n"
                "Yes = take it out and record again\nNo = keep it"):
            speakers.set_aside(path)
            self._work(self.identifier.refresh, lambda _: self._refresh_people())
            self._say("Recording taken out. Please record again.")
            return
        self._refresh_people()
        self._say(f"Saved a recording for {name}.")

    def _refresh_people(self):
        for child in self.people.winfo_children():
            child.destroy()
        rows = [(speakers.display_name(name), len(paths), "Registered", 10)
                for _, name, paths in speakers.list_people()]
        rows += [(speakers.display_name(name), len(paths), "Stranger", 3)
                 for name, paths in speakers.list_strangers()]
        if not rows:
            label(self.people, "Nobody yet. Type a name above and press Record.", 14, SOFT).pack(pady=24)
        for name, count, kind, goal in rows:
            row = ctk.CTkFrame(self.people, fg_color="transparent")
            row.pack(fill="x", padx=8, pady=5)
            label(row, name, 15, bold=True, width=170, anchor="w").pack(side="left")
            label(row, kind, 13, SOFT, width=100, anchor="w").pack(side="left")
            bar = ctk.CTkProgressBar(row, height=9, width=220, fg_color=LINE,
                                     progress_color=GREEN if count >= goal else ORANGE)
            bar.set(min(count / goal, 1))
            bar.pack(side="left", padx=10)
            left = goal - count
            label(row, f"{count} recording{'s' * (count != 1)}" + (f", {left} more needed" if left > 0 else ", complete"),
                  13, SOFT).pack(side="left", padx=8)

    # --- Pitch -------------------------------------------------------------
    def _build_pitch(self, page):
        self._title(page, "Pitch analysis", "Choose a recording to see its pitch. Then add noise to compare "
                    "the old method (ACF) with our hybrid method.")
        row = ctk.CTkFrame(page, fg_color="transparent")
        row.pack(fill="x", pady=(0, 12))
        self._button(row, "Choose a recording", self._choose_pitch_file, True, 170).pack(side="left")
        label(row, "Add noise", 13, SOFT).pack(side="left", padx=(22, 8))
        self.noise = ctk.CTkSegmentedButton(row, values=["None", "Light", "Medium", "Heavy"], height=36,
                                            font=font(13), **CHOICE,
                                            command=lambda _: self._run_pitch())
        self.noise.set("None")
        self.noise.pack(side="left")
        self.work_buttons.append(self.noise)
        box = card(page)
        box.pack(fill="x", pady=(0, 12))
        self.pitch_text = label(box, "No recording chosen yet.", 16, bold=True)
        self.pitch_text.pack(anchor="w", padx=20, pady=(12, 0))
        self.pitch_note = label(box, "", 12, SOFT)
        self.pitch_note.pack(anchor="w", padx=20, pady=(0, 10))
        self.pitch_plot = Plot(page)

    def _choose_pitch_file(self):
        path = filedialog.askopenfilename(title="Choose a recording", filetypes=FILE_TYPES)
        if path:
            try:
                self.pitch_audio = au.normalize(au.load(path))
            except ValueError as exc:
                messagebox.showerror("Problem", str(exc))
                return
            self.pitch_file = Path(path).name
            self._run_pitch()

    def _run_pitch(self):
        if self.pitch_audio is None:
            self._say("Choose a recording first.")
            return
        level = {"None": None, "Light": 10, "Medium": 5, "Heavy": 0}[self.noise.get()]
        clean = self.pitch_audio

        def task():
            truth = pitch_line(clean)[0]
            if level is None:
                return clean, truth, None, None
            noisy = au.add_noise(clean, np.random.default_rng(1).normal(size=len(clean)), level)
            voiced = np.isfinite(truth)
            lines = [np.where(voiced, pitch.estimate(noisy, m)[:len(truth)], np.nan) for m in ("ACF", "Hybrid")]
            return noisy, truth, *lines
        if self._work(task, self._show_pitch):
            self._say("Measuring the pitch...")

    def _show_pitch(self, data):
        sound, truth, old, ours = data
        waves, axis = self.pitch_plot.clear()
        draw_wave(waves, sound)
        good, note = truth[np.isfinite(truth)], self.pitch_file
        if not len(good):
            text = "No pitch found in this recording."
            draw_pitch(axis, [])
        elif old is None:
            text = (f"Middle {np.median(good):.0f} Hz      Lowest {np.percentile(good, 2):.0f} Hz"
                    f"      Highest {np.percentile(good, 98):.0f} Hz")
            draw_pitch(axis, [(truth, BLUE, "Hybrid (APS + CAMDF)")])
        else:
            wrong = [np.mean(np.abs(line[np.isfinite(truth)] / good - 1) > 0.1) for line in (old, ours)]
            text = f"Wrong pitch in noise:   ACF {wrong[0]:.1%}      Our hybrid {wrong[1]:.1%}"
            note += "   (compared with our own result on the clean sound)"
            draw_pitch(axis, [(old, ORANGE, "ACF in noise"), (ours, BLUE, "Hybrid in noise")])
        self.pitch_text.configure(text=text)
        self.pitch_note.configure(text=note)
        self.pitch_plot.draw()
        self._say("Finished.")

    # --- Results -----------------------------------------------------------
    def _build_results(self, page):
        self._title(page, "Results", "Tests every saved voice and chooses the best setting. "
                    "Run it again whenever you add recordings.")
        row = ctk.CTkFrame(page, fg_color="transparent")
        row.pack(fill="x", pady=(0, 12))
        self._button(row, "Test the system now", self._evaluate, True, 180).pack(side="left")
        self._button(row, "Remove weak recordings", self._remove_weak, width=190).pack(side="left", padx=10)
        self._button(row, "Open results folder", self._open_results, needs_idle=False).pack(side="left")
        self.reports = {"Our voices": ("speaker_results.txt", "confusion_matrix.png"),
                        "60 outside people": ("outside_dataset_results.txt", None),
                        "Pitch methods": ("pitch_results.txt", "pitch_comparison.png"),
                        "Emotion": ("emotion_results.txt", "emotion_confusion.png")}
        self.which = ctk.CTkSegmentedButton(page, values=list(self.reports), height=36, font=font(13),
                                            **CHOICE,
                                            command=lambda _: self._show_report())
        self.which.set("Our voices")
        self.which.pack(anchor="w", pady=(0, 12))
        body = ctk.CTkFrame(page, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure((0, 1), weight=1, uniform="half")
        body.grid_rowconfigure(0, weight=1)
        left, right = card(body), card(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.report = ctk.CTkTextbox(left, font=ctk.CTkFont(family="Consolas", size=12), wrap="word",
                                     fg_color=CARD, text_color=INK)
        self.report.pack(fill="both", expand=True, padx=10, pady=10)
        self.chart = label(right, "", 13, SOFT)
        self.chart.pack(expand=True, padx=10, pady=10)
        self._show_report()

    def _open_results(self):
        RESULTS_DIR.mkdir(exist_ok=True)
        if sys.platform == "win32":
            os.startfile(RESULTS_DIR)
        else:
            self._say(f"The results are in {RESULTS_DIR}")

    def _remove_weak(self):
        if not self.weak:
            messagebox.showinfo("Weak recordings", "None found. If you have not pressed "
                                "'Test the system now' yet, do that first.")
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
        self._say("Removed. Now record new ones in Register, then test again.")

    def _evaluate(self):
        def task():
            self.weak = evaluate.run(self._progress)[1]
            self.identifier.refresh()

        def done(_):
            self.which.set("Our voices")
            self._show_report()
            self._say("Test finished.")
        if self._work(task, done):
            self._say("Testing...")

    def _show_report(self):
        from PIL import Image
        text, image = self.reports[self.which.get()]
        report = RESULTS_DIR / text
        set_text(self.report, report.read_text(encoding="utf-8") if report.exists()
                 else "No results yet.\nPress 'Test the system now'.")
        if image and (RESULTS_DIR / image).exists():
            with Image.open(RESULTS_DIR / image) as opened:
                picture = opened.copy()
            size = (430, int(430 * picture.height / picture.width))
            self.chart.configure(image=ctk.CTkImage(picture, size=size), text="")
        else:
            self.chart.configure(image=ctk.CTkImage(Image.new("RGB", (1, 1), CARD), size=(1, 1)),
                                 text="No chart for this test.")

    # --- History -----------------------------------------------------------
    def _build_history(self, page):
        self._title(page, "History", "Every finished answer, newest first.")
        row = ctk.CTkFrame(page, fg_color="transparent")
        row.pack(fill="x", pady=(0, 12))
        self._button(row, "Save as Excel file", self._save_history, True, 170, False).pack(side="left")
        self._button(row, "Clear history", self._clear_history, needs_idle=False).pack(side="left", padx=10)
        box = card(page)
        box.pack(fill="both", expand=True)
        self.history = ctk.CTkTextbox(box, font=ctk.CTkFont(family="Consolas", size=13), wrap="none",
                                      fg_color=CARD, text_color=INK)
        self.history.pack(fill="both", expand=True, padx=10, pady=10)
        self._refresh_history()

    def _refresh_history(self):
        lines = [f"{'Time':<21}{'Speaker':<16}{'Match':<8}{'Emotion':<11}{'Gender':<21}{'Pitch':<9}Source"]
        for when, who, score, mood, gender, f0, _, source in history.latest():
            lines.append(f"{when:<21}{who:<16}{score:<8.2f}{mood or '-':<11}{gender:<21}"
                         f"{'-' if f0 is None else f'{f0:.0f} Hz':<9}{source}")
        set_text(self.history, "\n".join(lines) if len(lines) > 1 else "Nothing yet. Use the Identify page first.")

    def _save_history(self):
        rows = history.latest(100000)
        if not rows:
            messagebox.showinfo("History", "There is nothing to save yet.")
            return
        path = filedialog.asksaveasfilename(title="Save history", defaultextension=".csv",
                                            initialfile="voice_history.csv", filetypes=[("Excel (CSV)", "*.csv")])
        if path:
            try:
                with open(path, "w", newline="", encoding="utf-8-sig") as file:
                    writer = csv.writer(file)
                    writer.writerow(history.COLUMNS)
                    writer.writerows(rows)
            except OSError:
                messagebox.showerror("Problem", "The file could not be saved. If it is open in Excel, close it first.")
                return
            self._say("History saved.")

    def _clear_history(self):
        if messagebox.askyesno("Clear history?", "Delete all saved answers? This cannot be undone.\n"
                               "Your voice recordings are not affected."):
            history.clear()
            self._refresh_history()
            self._say("History cleared.")


class Plot:
    """Two matplotlib pictures (sound and pitch) inside a card."""

    def __init__(self, parent):
        box = card(parent)
        box.pack(fill="both", expand=True)
        self.figure = Figure(figsize=(8, 2.6), dpi=95, layout="constrained", facecolor=CARD)
        self.canvas = FigureCanvasTkAgg(self.figure, master=box)
        self.canvas.get_tk_widget().configure(highlightthickness=0, background=CARD)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=10)
        waves, line = self.clear()
        draw_wave(waves, np.zeros(SAMPLE_RATE * 5, dtype=np.float32))
        draw_pitch(line, [])

    def clear(self):
        self.figure.clear()
        return self.figure.subplots(2, 1, sharex=True, height_ratios=[2, 3])

    def draw(self):
        self.canvas.draw_idle()


def style_axes(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(LINE)
    axis.tick_params(colors=SOFT, length=0, labelsize=8)


def draw_wave(axis, sound):
    axis.plot(np.arange(len(sound)) / SAMPLE_RATE, sound, color="#94A0B4", linewidth=0.5)
    axis.set_ylabel("Sound", color=SOFT, fontsize=9)
    axis.set_yticks([])
    axis.margins(x=0.01)
    style_axes(axis)


def draw_pitch(axis, lines):
    for values, color, name in lines:
        axis.plot(np.arange(len(values)) * 0.01, values, ".", color=color, markersize=3.5, label=name)
    axis.set_ylim(50, 460)
    axis.set_ylabel("Pitch (Hz)", color=SOFT, fontsize=9)
    axis.set_xlabel("Seconds", color=SOFT, fontsize=9)
    axis.grid(axis="y", color=LINE, linewidth=0.8)
    if any(name for *_, name in lines):
        axis.legend(loc="upper right", fontsize=8, markerscale=2, frameon=False)
    style_axes(axis)


def set_text(box, text):
    box.configure(state="normal")
    box.delete("1.0", tk.END)
    box.insert("1.0", text)
    box.configure(state="disabled")


if __name__ == "__main__":
    ctk.set_appearance_mode("light")
    App().mainloop()
