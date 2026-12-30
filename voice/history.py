"""Every final answer is stored in a small SQLite database."""
import sqlite3
from contextlib import closing
from datetime import datetime

from .config import DATA_DIR, HISTORY_DB


def _open():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(HISTORY_DB)
    db.execute("""CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY, time TEXT, speaker TEXT, score REAL,
        gender TEXT, median_f0 REAL, seconds REAL, source TEXT)""")
    return db


def add(result, source):
    with closing(_open()) as db, db:
        db.execute("INSERT INTO history (time, speaker, score, gender, median_f0, seconds, source)"
                   " VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (f"{datetime.now():%Y-%m-%d %H:%M:%S}", result.speaker, result.score,
                    result.gender, result.median_f0, result.seconds_taken, source))


def latest(limit=200):
    with closing(_open()) as db:
        return db.execute("SELECT time, speaker, score, gender, median_f0, seconds, source"
                          " FROM history ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
