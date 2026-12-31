"""Voice Analysis System - start it with 2_START_APP.bat, or:  python app.py

This program does all the work and shows its pages (folder ui/) in a window of
the Edge or Chrome browser. Everything stays on this computer.
"""
import base64
import csv
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

from voice import audio as au
from voice import emotion, encoder, esp32, evaluate, history, pitch, speakers, spectrum
from voice.analysis import LiveListener, analyze, pitch_line
from voice.config import RECORD_SECONDS, RESULTS_DIR, ROOT, SAMPLE_RATE

UI = ROOT / "ui"
DEVICES = {"laptop": "Laptop microphone", "esp32": "ESP32 microphone"}
NOISE = {"none": None, "light": 10, "medium": 5, "heavy": 0}
FILE_KINDS = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
              ".woff2": "font/woff2", ".svg": "image/svg+xml"}


def encode(picture):
    return base64.b64encode(picture.tobytes()).decode()


def numbers(values):
    """F0 line for the page: null where there is no pitch."""
    return [None if not np.isfinite(v) else round(float(v), 1) for v in values]


def describe(result, source, finished):
    return {"speaker": result.speaker, "status": result.status, "score": result.score,
            "scores": sorted(result.scores.items(), key=lambda x: -x[1])[:5],
            "gender": result.gender, "emotion": result.emotion, "emotions": result.emotion_scores,
            "f0": numbers(result.f0), "median": result.median_f0, "speech": result.speech_seconds,
            "snr": result.snr, "taken": result.seconds_taken, "start": result.start,
            "source": source, "finished": finished, "time": time.strftime("%H:%M:%S")}


class Engine:
    """Everything the buttons do. One job runs at a time, in the background."""

    def __init__(self):
        self.identifier = speakers.Identifier()
        self.pages = []                   # one queue of news per open page
        self.lock = threading.Lock()
        self.busy = True
        self.listening = False
        self.device = "laptop"
        self.message = "Starting..."
        self.weak = []
        self.doubtful = None              # last recording that did not match its person
        self.pitch_audio = None
        self.pitch_name = ""

    # --- news for the page -------------------------------------------------
    def tell(self, kind, **data):
        for page in list(self.pages):
            page.put({"kind": kind, **data})

    def say(self, message):
        self.message = message
        self.tell("state", **self.state())

    def state(self):
        return {"busy": self.busy, "listening": self.listening, "device": self.device, "message": self.message,
                "threshold": self.identifier.threshold, "people": len(self.identifier.profiles),
                "seconds": RECORD_SECONDS}

    def run(self, task, message):
        """Start a job; ValueError if another one is still running."""
        with self.lock:
            if self.busy:
                raise ValueError("Please wait, the previous job is still running.")
            self.busy = True
        self.say(message)
        threading.Thread(target=self._job, args=(task,), daemon=True).start()

    def _job(self, task):
        message = "Ready"
        try:
            message = task() or message
        except Exception as exc:
            message = "Please try again."
            self.tell("problem", text=str(exc) or type(exc).__name__)
        self.busy = self.listening = False
        self.say(message)

    def prepare(self):
        self.say("Loading the voice models...")
        encoder.embed(np.random.default_rng(0).normal(0, 0.1, SAMPLE_RATE).astype(np.float32))
        try:
            emotion.load(self.say)
        except OSError:                   # no internet for the first download
            self.tell("problem", text="The emotion model could not be downloaded, so emotion is switched off. "
                      "Everything else works. Connect to the internet, close the app and start it again.")
        count = self.identifier.refresh(self.say)
        self.tell("people")
        return f"Ready. {count} registered people." if count else "Ready. Register a person first."

    # --- microphone --------------------------------------------------------
    def microphone(self):
        return esp32.Esp32Microphone() if self.device == "esp32" else au.Microphone()

    def listen(self):
        def task():
            device, microphone = self.device, self.microphone()
            listener, picture = LiveListener(self.identifier, device), spectrum.LivePicture()
            microphone.start()
            microphone.take()
            self.tell("clear")
            self.say("Listening. Please speak.")
            heard = 0
            sounds, answers = queue.SimpleQueue(), threading.Thread(
                target=lambda: self._answer(sounds, listener, microphone, device), daemon=True)
            answers.start()
            try:
                while self.listening:
                    time.sleep(0.08)
                    sound = microphone.take()
                    if len(sound):
                        heard += len(sound)
                        sounds.put(sound)
                        self.show_sound(sound, picture, heard)
            finally:
                sounds.put(None)
                answers.join()
                microphone.stop()
            return "Stopped listening."
        self.listening = True
        try:
            self.run(task, "Opening the microphone...")
        except ValueError:
            self.listening = False
            raise

    def _answer(self, sounds, listener, microphone, device):
        """Runs beside the listening loop, so that the live picture never stops."""
        while True:
            parts = [sounds.get()]
            while not sounds.empty():
                parts.append(sounds.get())
            if parts[-1] is None:
                return
            try:
                news = listener.step(np.concatenate(parts))
                while news:
                    result, finished = news
                    if device == "esp32":
                        microphone.light(result.status == "known")
                    self.show_result(result, DEVICES[device], finished)
                    news = listener.step(np.zeros(0, np.float32)) if len(listener.arrived) else None
            except Exception as exc:
                self.tell("problem", text=str(exc))
                self.listening = False
                return

    def show_sound(self, sound, picture, heard):
        level = 20 * np.log10(np.sqrt(np.mean(sound**2)) + 1e-6)
        columns = picture.add(sound)
        self.tell("sound", level=float(np.clip((level + 65) / 50, 0, 1)), at=heard / SAMPLE_RATE,
                  columns=encode(columns))

    def show_result(self, result, source, finished):
        self.tell("result", **describe(result, source, finished))
        if finished and result.status != "silent":
            history.add(result, source)
            self.tell("history")

    def identify_file(self, name, sound):
        def task():
            result = analyze(sound, self.identifier)
            self.tell("picture", columns=encode(spectrum.picture(result.audio)))
            self.show_result(result, name, True)
            return "Finished."
        self.run(task, "Analysing the file...")

    # --- people ------------------------------------------------------------
    def people(self):
        def files(paths):
            return [{"id": f"{p.parent.parent.name}/{p.parent.name}/{p.name}", "name": p.name,
                     "esp32": p.stem.endswith("_esp32")} for p in paths]
        return {"registered": [{"name": speakers.display_name(name), "files": files(paths)}
                               for _, name, paths in speakers.list_people()],
                "strangers": [{"name": name.replace("_", " "), "files": files(paths)}
                              for name, paths in speakers.list_strangers()]}

    def find_file(self, wanted):
        """Only recordings that are in the lists can be played or removed."""
        listed = [p for _, _, paths in speakers.list_people() for p in paths]
        listed += [p for _, paths in speakers.list_strangers() for p in paths]
        for path in listed:
            if f"{path.parent.parent.name}/{path.parent.name}/{path.name}" == wanted:
                return path
        raise ValueError("This recording does not exist any more.")

    def record(self, name, stranger):
        if not name.strip():
            raise ValueError("Please type the person's name first.")

        def task():
            device, microphone, picture = self.device, self.microphone(), spectrum.LivePicture()
            microphone.start()
            blocks, heard = [], 0
            try:
                time.sleep(1.0)           # microphones need a moment to wake up
                microphone.take()
                self.tell("clear")
                end = time.monotonic() + RECORD_SECONDS
                while (left := end - time.monotonic()) > 0:
                    self.tell("countdown", left=left)
                    time.sleep(0.08)
                    sound = microphone.take()
                    if len(sound):
                        heard += len(sound)
                        blocks.append(sound)
                        self.show_sound(sound, picture, heard)
            finally:
                microphone.stop()
                self.tell("countdown", left=0)
            if not blocks:
                raise ValueError("The microphone sent no sound.")
            return self._store(name, au.to_standard(np.concatenate(blocks), SAMPLE_RATE), stranger, device)
        self.run(task, "Get ready to speak...")

    def add_file(self, name, stranger, sound):
        if not name.strip():
            raise ValueError("Please type the person's name first.")
        self.run(lambda: self._store(name, sound, stranger, "laptop"), "Checking the recording...")

    def _store(self, name, sound, stranger, device):
        """Save, then compare with the same person's earlier recordings."""
        if stranger:
            speakers.add_stranger(name, sound)
        else:
            path = speakers.add_recording(name, sound, device)
            prints = speakers.voiceprints_of(speakers.recordings(path.parent))
            earlier = [v for p, v in prints.items() if p != path]
            if len(earlier) >= 2 and path in prints:
                match = float(prints[path] @ speakers.centre(earlier))
                if match < 0.5:
                    self.doubtful = path
                    self.tell("doubt", name=name, match=match)
            self.identifier.refresh(self.say)
        self.tell("people")
        return f"Saved a recording for {name}."

    def remove(self, paths):
        def task():
            for path in paths:
                speakers.set_aside(path)
            self.identifier.refresh(self.say)
            self.tell("people")
            return "Removed. The files are in data/removed_recordings."
        self.run(task, "Removing...")

    # --- pitch -------------------------------------------------------------
    def measure_pitch(self, noise):
        if self.pitch_audio is None:
            raise ValueError("Choose a recording first.")
        clean, level, name = self.pitch_audio, NOISE[noise], self.pitch_name

        def task():
            truth = pitch_line(clean)[0]
            voiced = np.isfinite(truth)
            data = {"name": name, "noise": noise, "hybrid": numbers(truth)}
            sound = clean
            if voiced.any():
                good = truth[voiced]
                data.update(middle=float(np.median(good)), low=float(np.percentile(good, 2)),
                            high=float(np.percentile(good, 98)))
                if level is not None:
                    sound = au.add_noise(clean, np.random.default_rng(1).normal(size=len(clean)), level)
                    for key, method in (("acf", "ACF"), ("hybrid", "Hybrid")):
                        line = np.where(voiced, pitch.estimate(sound, method)[:len(truth)], np.nan)
                        data[key] = numbers(line)
                        data[key + "_wrong"] = float(np.mean(np.abs(line[voiced] / good - 1) > 0.1))
            self.tell("pitch", columns=encode(spectrum.picture(sound)), **data)
            return "Finished."
        self.run(task, "Measuring the pitch...")

    # --- results, hardware -------------------------------------------------
    def evaluate(self):
        def task():
            self.weak = evaluate.run(self.say)[1]
            self.identifier.refresh()
            self.tell("results")
            return "Test finished."
        self.run(task, "Testing every recording...")

    def results(self):
        found = {}
        for name in ("speaker", "outside_dataset", "pitch", "emotion"):
            text, data = RESULTS_DIR / f"{name}_results.txt", RESULTS_DIR / f"{name}_results.json"
            found[name] = {"text": text.read_text(encoding="utf-8") if text.exists() else None,
                           "data": json.loads(data.read_text(encoding="utf-8")) if data.exists() else None}
        found["weak"] = len(self.weak)
        return found

    def check_hardware(self):
        def task():
            picture, heard = spectrum.LivePicture(), [0]

            def hear(sound):
                if len(sound):
                    heard[0] += len(sound)
                    self.show_sound(sound, picture, heard[0])
            steps = esp32.check(self.say, hear)
            good = len(steps) == 3 and all(ok for _, ok, _ in steps)
            if good:
                self.device = "esp32"
            self.tell("hardware", steps=steps)
            return "The ESP32 microphone works." if good else "The ESP32 is not ready yet."
        self.run(task, "Testing the ESP32...")


class Page(BaseHTTPRequestHandler):
    engine = None
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def send(self, body, kind="application/json", status=200, **headers):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def is_ours(self):
        """Other websites must not be able to use the microphone or the voices."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        place = urlsplit(self.path)
        if not self.is_ours():
            return self.send(b"", status=403)
        engine, path = self.engine, unquote(place.path)
        if path == "/api/news":
            return self.news()
        if path == "/api/state":
            return self.send(engine.state())
        if path == "/api/people":
            return self.send(engine.people())
        if path == "/api/results":
            return self.send(engine.results())
        if path == "/api/history":
            return self.send(history.latest())
        if path == "/api/history.csv":
            text = io.StringIO()
            csv.writer(text).writerows([history.COLUMNS, *history.latest(100000)])
            return self.send(text.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8",
                             Content_Disposition='attachment; filename="voice_history.csv"')
        if path == "/api/recording":
            try:
                sound = au.load(engine.find_file(parse_qs(place.query).get("id", [""])[0]))
            except ValueError as exc:
                return self.send({"problem": str(exc)}, status=404)
            wav = io.BytesIO()
            au.write(wav, au.normalize(sound))
            return self.send(wav.getvalue(), "audio/wav")
        file = (UI / path.lstrip("/")).resolve() if path != "/" else UI / "index.html"
        if UI.resolve() in file.resolve().parents and file.is_file():
            return self.send(file.read_bytes(), FILE_KINDS.get(file.suffix, "text/plain"))
        return self.send(b"", status=404)

    def news(self):
        """A connection that stays open: the page hears about everything at once."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        mine = queue.Queue()
        mine.put({"kind": "state", **self.engine.state()})
        self.engine.pages.append(mine)
        try:
            while True:
                try:
                    message = f"data: {json.dumps(mine.get(timeout=2))}\n\n"
                except queue.Empty:
                    message = ": still here\n\n"
                self.wfile.write(message.encode())
                self.wfile.flush()
        except OSError:
            pass
        finally:
            self.engine.pages.remove(mine)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if not self.is_ours() or self.headers.get("X-Voice-App") != "1":
            return self.send(b"", status=403)
        place = urlsplit(self.path)
        given = {k: v[0] for k, v in parse_qs(place.query).items()}
        try:
            self.act(place.path.removeprefix("/api/"), given, body)
            self.send({"ok": True})
        except ValueError as exc:
            self.send({"problem": str(exc)}, status=400)
        except Exception as exc:
            self.send({"problem": f"{type(exc).__name__}: {exc}"}, status=500)

    def act(self, action, given, body):
        engine, name, stranger = self.engine, given.get("name", ""), given.get("stranger") == "1"
        if action == "listen":
            if engine.listening:
                engine.listening = False
            else:
                engine.listen()
        elif action == "device":
            if engine.busy:
                raise ValueError("Stop listening first, then choose another microphone.")
            if given.get("name") not in DEVICES:
                raise ValueError("Unknown microphone.")
            engine.device = given["name"]
            engine.say(f"{DEVICES[engine.device]} selected.")
        elif action == "record":
            engine.record(name, stranger)
        elif action == "upload":
            sound = au.load(io.BytesIO(body), given.get("file", "sound"))
            if given.get("for") == "identify":
                engine.identify_file(given.get("file", "Sound file"), sound)
            elif given.get("for") == "register":
                engine.add_file(name, stranger, sound)
            else:
                engine.pitch_audio, engine.pitch_name = au.normalize(sound), given.get("file", "")
                engine.measure_pitch(given.get("noise", "none"))
        elif action == "pitch":
            engine.measure_pitch(given.get("noise", "none"))
        elif action == "remove":
            engine.remove([engine.find_file(given.get("id", ""))])
        elif action == "remove-doubtful":
            if engine.doubtful is not None and engine.doubtful.exists():
                engine.remove([engine.doubtful])
            engine.doubtful = None
        elif action == "remove-weak":
            paths, engine.weak = [t.path for t in engine.weak if t.path.exists()], []
            engine.remove(paths)
        elif action == "test":
            engine.evaluate()
        elif action == "hardware":
            engine.check_hardware()
        elif action == "clear-history":
            history.clear()
            engine.tell("history")
        elif action == "open-results":
            RESULTS_DIR.mkdir(exist_ok=True)
            if sys.platform == "win32":
                os.startfile(RESULTS_DIR)
        else:
            raise ValueError("Unknown button.")


def open_window(address):
    """A clean window without tabs and address bar, if Edge or Chrome is there."""
    folders = [os.environ.get(k, "") for k in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData")]
    for program in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
        for folder in folders:
            if folder and (Path(folder) / program).exists():
                subprocess.Popen([str(Path(folder) / program), f"--app={address}", "--start-maximized"])
                return
    webbrowser.open(address)


def main(show=True, port=0):
    engine = Page.engine = Engine()
    server = ThreadingHTTPServer(("127.0.0.1", port), Page)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"The app is open. If you do not see it, open this address in your browser:\n  {address}\n\n"
          "Keep this window open while you use the app.", flush=True)
    threading.Thread(target=engine._job, args=(engine.prepare,), daemon=True).start()
    if show:
        open_window(address)
    seen, alone_since = False, time.monotonic()
    while True:                            # stop when the window has been closed for a while
        time.sleep(1)
        if engine.pages:
            seen, alone_since = True, time.monotonic()
        elif seen and time.monotonic() - alone_since > 12:
            engine.listening = False
            time.sleep(1)
            return


if __name__ == "__main__":
    main(show="--no-window" not in sys.argv, port=int(os.environ.get("VOICE_APP_PORT", 0)))
