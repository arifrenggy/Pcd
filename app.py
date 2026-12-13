import json, os, sqlite3, uuid, datetime, joblib, cv2, numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, g
from core.lbp_knn import CLASSES, EXTS, extract, check_image, knn_predict, lbp_visual
from core.fabric_info import FABRICS, NOTE

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-change-me")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
UP, DB = "static/uploads", "instance/history.db"
os.makedirs(UP, exist_ok=True); os.makedirs("instance", exist_ok=True)
_model = {}

def model():
    if "m" not in _model and os.path.exists("model/model.joblib"):
        _model["m"] = joblib.load("model/model.joblib")
    return _model.get("m")

def metrics():
    return json.load(open("model/metrics.json")) if os.path.exists("model/metrics.json") else None

def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB); g.db.row_factory = sqlite3.Row
        g.db.execute("""CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, image TEXT, gray TEXT, lbp TEXT,
                        label TEXT, confidence REAL, status TEXT, detail TEXT, created TEXT)""")
    return g.db

@app.teardown_appcontext
def close(_):
    d = g.pop("db", None)
    if d: d.close()

@app.context_processor
def inject():
    return {"fabrics": FABRICS, "note": NOTE}

@app.route("/")
def dashboard():
    return render_template("index.html", trained=model() is not None)

@app.route("/classify", methods=["GET", "POST"])
def classify():
    if request.method == "GET":
        return render_template("classify.html", trained=model() is not None)
    m, f = model(), request.files.get("image")
    if m is None:
        flash("Model belum dilatih. Jalankan train.py terlebih dahulu.", "danger"); return redirect(url_for("classify"))
    if not f or not f.filename.lower().endswith(EXTS):
        flash("Pilih file gambar (JPG, PNG, BMP, atau WEBP).", "danger"); return redirect(url_for("classify"))
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        flash("File tidak dapat dibaca sebagai gambar.", "danger"); return redirect(url_for("classify"))
    feat, resized, gray, code = extract(img, m.get('cfg'))
    uid = uuid.uuid4().hex[:12]
    paths = {k: f"{UP}/{uid}_{k}.png" for k in ("orig", "gray", "lbp")}
    cv2.imwrite(paths["orig"], resized); cv2.imwrite(paths["gray"], gray); cv2.imwrite(paths["lbp"], lbp_visual(code))
    msg = check_image(gray)
    if msg: res, status, label, conf = {"reason": msg}, "invalid", None, None
    else:
        res = knn_predict(m, feat)
        res["feature_dim"] = int(len(feat))
        status = "unknown" if res["unknown"] else "ok"
        label, conf = (None, None) if res["unknown"] else (res["pred"], res["confidence"])
    cur = db().execute("INSERT INTO history(image,gray,lbp,label,confidence,status,detail,created) VALUES(?,?,?,?,?,?,?,?)",
        (paths["orig"], paths["gray"], paths["lbp"], label, conf, status, json.dumps(res),
         datetime.datetime.now().strftime("%d-%m-%Y %H:%M")))
    db().commit()
    return redirect(url_for("result", rid=cur.lastrowid))

@app.route("/result/<int:rid>")
def result(rid):
    r = db().execute("SELECT * FROM history WHERE id=?", (rid,)).fetchone()
    if not r: return redirect(url_for("history"))
    return render_template("result.html", r=r, res=json.loads(r["detail"]), info=FABRICS.get(r["label"]), classes=CLASSES)

@app.route("/info")
def info():
    return render_template("info.html")

@app.route("/evaluation")
def evaluation():
    return render_template("evaluation.html", m=metrics())

@app.route("/history")
def history():
    return render_template("history.html", rows=db().execute("SELECT * FROM history ORDER BY id DESC").fetchall())

if __name__ == "__main__":
    app.run(debug=True)
