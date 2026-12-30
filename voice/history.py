"""Every final answer is stored in a small SQLite database."""
import sqlite3
from contextlib import closing
from datetime import datetime

from .config import DATA_DIR, HISTORY_DB


COLUMNS = ["Time", "Speaker", "Match", "Emotion", "Gender", "Pitch (Hz)", "Seconds taken", "Source"]


def _open():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(HISTORY_DB)
    db.execute("""CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY, time TEXT, speaker TEXT, score REAL,
        gender TEXT, median_f0 REAL, seconds REAL, source TEXT, emotion TEXT)""")
    if "emotion" not in [column[1] for column in db.execute("PRAGMA table_info(history)")]:
        db.execute("ALTER TABLE history ADD COLUMN emotion TEXT")     # made by an older version
    return db


def add(result, source):
    with closing(_open()) as db, db:
        db.execute("INSERT INTO history (time, speaker, score, gender, median_f0, seconds, source, emotion)"
                   " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                   (f"{datetime.now():%Y-%m-%d %H:%M:%S}", result.speaker, result.score,
                    result.gender, result.median_f0, result.seconds_taken, source, result.emotion))


def latest(limit=200):
    with closing(_open()) as db:
        return db.execute("SELECT time, speaker, score, emotion, gender, median_f0, seconds, source"
                          " FROM history ORDER BY id DESC LIMIT ?", (limit,)).fetchall()


def clear():
    with closing(_open()) as db, db:
        db.execute("DELETE FROM history")
