from flask import Flask, jsonify, Response, request, send_from_directory
from flask_cors import CORS
import sqlite3
import cv2
import face_recognition
import numpy as np
import os
import threading
from datetime import datetime

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)

# ── Serve HTML pages ───────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(".", "login.html")

@app.route("/dashboard")
def dashboard():
    return send_from_directory(".", "dashboard.html")

# ── DB helper ──────────────────────────────────────────────
DB = "attendance.db"

def get_conn():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                sno       INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                name       TEXT,
                date       TEXT,
                time       TEXT,
                status     TEXT
            )
        """)
        conn.commit()

init_db()

# ── Face-recognition state ─────────────────────────────────
DATASET = "dataset"
known_encodings = []
known_names     = []
known_ids       = []

camera      = None
cam_lock    = threading.Lock()
cam_running = False
last_frame  = None
current_recognized = {"sid": None, "name": None}

def load_encodings():
    global known_encodings, known_names, known_ids
    known_encodings, known_names, known_ids = [], [], []
    if not os.path.exists(DATASET):
        os.makedirs(DATASET)
        return
    for fname in os.listdir(DATASET):
        img = cv2.imread(os.path.join(DATASET, fname))
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encs = face_recognition.face_encodings(rgb)
        if encs:
            stem  = os.path.splitext(fname)[0]   # e.g. "106_Rudhra"
            parts = stem.split("_", 1)
            known_encodings.append(encs[0])
            known_ids.append(parts[0] if len(parts) > 1 else stem)
            known_names.append(parts[1] if len(parts) > 1 else stem)
    print(f"✅ Loaded {len(known_encodings)} face(s)")
    for i in range(len(known_ids)):
        print(f"   [{i}] id={known_ids[i]}  name={known_names[i]}")

load_encodings()

# ── Camera capture thread ──────────────────────────────────
def capture_loop():
    global camera, cam_running, last_frame, current_recognized
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    no_face_counter = 0

    while cam_running:
        ok, frame = camera.read()
        if not ok:
            continue

        small     = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        locs      = face_recognition.face_locations(rgb_small)
        encs      = face_recognition.face_encodings(rgb_small, locs)

        if not encs:
            no_face_counter += 1
            if no_face_counter > 10:
                current_recognized = {"sid": None, "name": None}
        else:
            no_face_counter = 0

        for enc, loc in zip(encs, locs):
            if not known_encodings:
                break
            dists = face_recognition.face_distance(known_encodings, enc)
            idx   = int(np.argmin(dists))
            print(f"DEBUG → best_dist={dists[idx]:.3f}  sid={known_ids[idx]}  name={known_names[idx]}")

            if dists[idx] < 0.55:
                name = known_names[idx]
                sid  = known_ids[idx]
                current_recognized = {"sid": sid, "name": name}
                y1, x2, y2, x1 = [v * 4 for v in loc]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 80), 2)
                cv2.putText(frame, name, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 80), 2)
            else:
                current_recognized = {"sid": None, "name": None}

        _, buf    = cv2.imencode(".jpg", frame)
        last_frame = buf.tobytes()

    camera.release()
    camera = None
    current_recognized = {"sid": None, "name": None}


def mark_present(student_id, name):
    today = str(datetime.now().date())
    now   = str(datetime.now().strftime("%H:%M:%S"))
    with get_conn() as conn:
        exists = conn.execute(
            "SELECT 1 FROM attendance WHERE student_id=? AND date=?",
            (student_id, today)
        ).fetchone()
        if not exists:
            conn.execute(
                "INSERT INTO attendance (student_id,name,date,time,status) VALUES(?,?,?,?,?)",
                (student_id, name, today, now, "Present")
            )
            conn.commit()
            print(f"✅ Marked present → id={student_id}  name={name}")


# ── Routes ─────────────────────────────────────────────────

@app.route("/camera/start", methods=["POST"])
def start_camera():
    global cam_running
    if cam_running:
        return jsonify({"status": "already_running"})
    cam_running = True
    t = threading.Thread(target=capture_loop, daemon=True)
    t.start()
    return jsonify({"status": "started"})

@app.route("/camera/stop", methods=["POST"])
def stop_camera():
    global cam_running
    cam_running = False
    return jsonify({"status": "stopped"})

@app.route("/camera/status")
def camera_status():
    return jsonify({"running": cam_running})

@app.route("/current_face")
def current_face():
    return jsonify(current_recognized)

@app.route("/video_feed")
def video_feed():
    def gen():
        while cam_running:
            if last_frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + last_frame + b"\r\n")
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/mark_present", methods=["POST"])
def manual_mark_present():
    data = request.get_json()
    sid  = data.get("student_id")
    name = data.get("name")
    if not sid or not name:
        return jsonify({"status": "error", "msg": "missing fields"}), 400
    mark_present(sid, name)
    return jsonify({"status": "ok"})

@app.route("/attendance/today")
def attendance_today():
    today = str(datetime.now().date())
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT student_id, name, time FROM attendance WHERE date=? AND status='Present'",
            (today,)
        ).fetchall()
    present_ids = {r["student_id"] for r in rows}
    records     = [{"student_id": r["student_id"],
                    "name": r["name"],
                    "time": r["time"]} for r in rows]
    return jsonify({"present_ids": list(present_ids), "records": records})

@app.route("/attendance/all")
def attendance_all():
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT student_id, name, date, time, status FROM attendance ORDER BY date DESC, time DESC"
        ).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/reload_encodings", methods=["POST"])
def reload():
    load_encodings()
    return jsonify({"status": "ok", "count": len(known_encodings)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=False, port=5000, threaded=True)