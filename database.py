import sqlite3
from datetime import datetime

DB_PATH = "history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate_text TEXT,
            confidence REAL,
            result_image TEXT,
            detected_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_detection(plate_text, confidence, result_image):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO detections (plate_text, confidence, result_image, detected_at) VALUES (?, ?, ?, ?)",
        (plate_text, confidence, result_image, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()

def get_history(limit=30):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, plate_text, confidence, result_image, detected_at FROM detections ORDER BY id DESC LIMIT ?",
        (limit,)
    ).fetchall()
    conn.close()
    return rows

def clear_all():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM detections")
    conn.commit()
    conn.close()