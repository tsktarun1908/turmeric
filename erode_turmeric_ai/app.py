import base64
import csv
import io
import math
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False
from flask import Flask, flash, jsonify, redirect, render_template, request, send_from_directory, url_for
from PIL import Image, ImageStat
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
RUNTIME_DIR = Path(tempfile.gettempdir()) / "erode_turmeric_ai" if IS_VERCEL else ROOT
UPLOAD_DIR = RUNTIME_DIR / "uploads" if IS_VERCEL else ROOT / "static" / "uploads"
_db_env = os.getenv("DB_PATH", "").strip()
DB_PATH = Path(_db_env) if _db_env else (RUNTIME_DIR / "turmeric.db")
ALLOWED = {"png", "jpg", "jpeg", "webp"}

app = Flask(
    __name__,
    template_folder=str(ROOT / "templates"),
    static_folder=str(ROOT / "static"),
)
app.secret_key = os.getenv("SECRET_KEY") or "change-this-development-secret"
# Stay under Vercel's 4.5 MB serverless request payload limit.
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

_db_initialized = False
_model_cache = {"mtime": None, "model": None}


def ensure_upload_dir():
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    return UPLOAD_DIR


def parse_optional_float(value):
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def parse_positive_float(value, field_name):
    parsed = parse_optional_float(value)
    if parsed is None or parsed <= 0:
        raise ValueError(f"{field_name} must be a positive number.")
    return parsed


def db():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    global _db_initialized
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(db()) as con:
        with con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS assessments(
                  id INTEGER PRIMARY KEY AUTOINCREMENT, farmer_name TEXT, variety TEXT,
                  image_name TEXT, visual_grade TEXT, visual_note TEXT,
                  curcumin REAL, moisture REAL, created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS listings(
                  id INTEGER PRIMARY KEY AUTOINCREMENT, farmer_name TEXT, phone TEXT,
                  variety TEXT, quantity REAL, expected_price REAL, notes TEXT,
                  created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS market_prices(
                  id INTEGER PRIMARY KEY AUTOINCREMENT, market_date TEXT, market TEXT,
                  variety TEXT, min_price REAL, max_price REAL, modal_price REAL
                );
                """
            )
            count = con.execute("SELECT COUNT(*) FROM market_prices").fetchone()[0]
            if count == 0:
                demo = [
                    ("2026-01-01", "Erode", "Finger", 14000, 16000, 15000),
                    ("2026-01-02", "Erode", "Finger", 14200, 16200, 15200),
                    ("2026-01-03", "Erode", "Finger", 14500, 16500, 15500),
                    ("2026-01-04", "Erode", "Bulb", 13000, 15000, 14000),
                    ("2026-01-05", "Erode", "Bulb", 13200, 15200, 14200),
                    ("2026-01-06", "Erode", "Finger", 14300, 16300, 15300),
                    ("2026-01-07", "Erode", "Finger", 14600, 16600, 15600),
                ]
                con.executemany(
                    "INSERT INTO market_prices(market_date,market,variety,min_price,max_price,modal_price) VALUES(?,?,?,?,?,?)",
                    demo,
                )
    _db_initialized = True


def ensure_db():
    if _db_initialized and DB_PATH.exists():
        return
    init_db()


@app.before_request
def before_request_init():
    if request.endpoint == "static":
        return
    ensure_db()


@app.errorhandler(413)
def file_too_large(_err):
    flash("Image is too large. Please upload a file under 4 MB.", "error")
    return redirect(url_for("assess"))


init_db()


def visual_assessment(path):
    """A basic image-colour screening demo, not a certified grading instrument."""
    with Image.open(path) as raw:
        image = raw.convert("RGB").resize((160, 160))
    pixels = list(image.getdata())
    # Approximate yellow/orange pixel proportion using simple RGB rules.
    yellow = sum(1 for r, g, b in pixels if r > 100 and g > 65 and r > g * 1.03 and g > b * 1.12)
    ratio = yellow / max(len(pixels), 1)
    brightness = sum(ImageStat.Stat(image).mean) / 3
    if ratio >= 0.45 and brightness >= 75:
        grade, note = "Visual Grade A", "Strong yellow/orange appearance detected."
    elif ratio >= 0.25:
        grade, note = "Visual Grade B", "Moderate yellow/orange appearance detected."
    else:
        grade, note = (
            "Needs Manual Inspection",
            "Colour signal is weak or image conditions may affect the result.",
        )
    return grade, note, round(ratio * 100, 1)


def make_preview_data_url(path, max_size=(640, 640)):
    """Return a compact inline data URL so result previews never 404 across serverless instances."""
    with Image.open(path) as raw:
        preview = raw.convert("RGB")
        preview.thumbnail(max_size)
        buf = io.BytesIO()
        preview.save(buf, format="JPEG", quality=82, optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def get_market_rows():
    with closing(db()) as con:
        return con.execute("SELECT * FROM market_prices ORDER BY market_date DESC, id DESC LIMIT 30").fetchall()


def _solve_linear_system(matrix, rhs):
    """Solve a small dense linear system with Gaussian elimination and partial pivoting."""
    size = len(rhs)
    augmented = [matrix[r][:] + [rhs[r]] for r in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(augmented[r][col]))
        if abs(augmented[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix in price model.")
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        pivot_val = augmented[col][col]
        for r in range(col + 1, size):
            factor = augmented[r][col] / pivot_val
            for c in range(col, size + 1):
                augmented[r][c] -= factor * augmented[col][c]
    weights = [0.0] * size
    for r in range(size - 1, -1, -1):
        weights[r] = (
            augmented[r][size] - sum(augmented[r][c] * weights[c] for c in range(r + 1, size))
        ) / augmented[r][r]
    return weights


def _load_price_model():
    """Fit a lightweight pure-Python ridge regression model (no pandas/scipy/sklearn)."""
    data_path = ROOT / "data" / "market_prices.csv"
    mtime = data_path.stat().st_mtime
    if _model_cache["model"] is not None and _model_cache["mtime"] == mtime:
        return _model_cache["model"]

    grade_map = {"Visual Grade A": 2.0, "Visual Grade B": 1.0, "Needs Manual Inspection": 0.0}
    features = []
    targets = []
    with data_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            variety_code = 1.0 if (row.get("variety") or "").strip() == "Finger" else 0.0
            grade_code = grade_map.get((row.get("grade") or "").strip(), 1.0)
            curcumin = parse_optional_float(row.get("curcumin"))
            moisture = parse_optional_float(row.get("moisture"))
            modal_price = parse_optional_float(row.get("modal_price"))
            if curcumin is None or moisture is None or modal_price is None:
                continue
            features.append([variety_code, grade_code, curcumin, moisture])
            targets.append(modal_price)

    if not features:
        raise ValueError("No valid training rows found in market_prices.csv.")

    n_rows = len(features)
    n_cols = len(features[0])
    means = [sum(row[j] for row in features) / n_rows for j in range(n_cols)]
    stds = [
        math.sqrt(sum((row[j] - means[j]) ** 2 for row in features) / n_rows) or 1.0
        for j in range(n_cols)
    ]
    y_mean = sum(targets) / n_rows
    std_x = [[(row[j] - means[j]) / stds[j] for j in range(n_cols)] for row in features]
    centered_y = [val - y_mean for val in targets]

    penalty = 1.0
    gram = [
        [
            sum(std_x[i][r] * std_x[i][c] for i in range(n_rows)) + (penalty if r == c else 0.0)
            for c in range(n_cols)
        ]
        for r in range(n_cols)
    ]
    rhs = [sum(std_x[i][r] * centered_y[i] for i in range(n_rows)) for r in range(n_cols)]
    weights = _solve_linear_system(gram, rhs)

    model = {
        "means": means,
        "stds": stds,
        "y_mean": y_mean,
        "weights": weights,
        "min_price": min(targets) * 0.85,
        "max_price": max(targets) * 1.15,
    }
    _model_cache.update({"mtime": mtime, "model": model})
    return model


def price_prediction(variety, visual_grade, curcumin, moisture):
    """Small transparent baseline trained from the local CSV/demo observations.
    Replace with a larger verified AGMARKNET/Erode dataset before real use.
    """
    model = _load_price_model()
    gc = {"Visual Grade A": 2.0, "Visual Grade B": 1.0, "Needs Manual Inspection": 0.0}.get(visual_grade, 1.0)
    cur = parse_optional_float(curcumin)
    moi = parse_optional_float(moisture)
    cur = cur if cur is not None else 3.0
    moi = moi if moi is not None else 10.0
    raw_features = [1.0 if variety == "Finger" else 0.0, gc, cur, moi]
    std_features = [
        (raw_features[j] - model["means"][j]) / model["stds"][j] for j in range(len(raw_features))
    ]
    estimate = model["y_mean"] + sum(
        model["weights"][j] * std_features[j] for j in range(len(std_features))
    )
    estimate = max(model["min_price"], min(model["max_price"], estimate))
    if not math.isfinite(estimate) or estimate <= 0:
        raise ValueError("Invalid price estimate.")
    # A displayed range is a simple uncertainty band, not a statistical confidence interval.
    return (
        round(estimate * 0.95),
        round(estimate * 1.05),
        round(estimate),
        "Demo model: replace sample data with verified historical market records.",
    )


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    safe_name = secure_filename(filename)
    if not safe_name:
        return jsonify({"error": "Invalid filename."}), 400
    ensure_upload_dir()
    return send_from_directory(UPLOAD_DIR, safe_name)


@app.route("/")
def index():
    with closing(db()) as con:
        total = con.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
        listings = con.execute("SELECT COUNT(*) FROM listings").fetchone()[0]
        latest = con.execute("SELECT * FROM market_prices ORDER BY market_date DESC, id DESC LIMIT 1").fetchone()
        recent = con.execute("SELECT * FROM assessments ORDER BY id DESC LIMIT 5").fetchall()
    return render_template("index.html", total=total, listings=listings, latest=latest, recent=recent)


@app.route("/assess", methods=["GET", "POST"])
def assess():
    if request.method == "POST":
        name = request.form.get("farmer_name", "").strip() or "Farmer"
        variety = request.form.get("variety", "Finger").strip() or "Finger"
        curcumin_raw = request.form.get("curcumin", "").strip()
        moisture_raw = request.form.get("moisture", "").strip()
        curcumin_val = parse_optional_float(curcumin_raw)
        moisture_val = parse_optional_float(moisture_raw)
        if curcumin_raw and (curcumin_val is None or not 0 <= curcumin_val <= 20):
            flash("Curcumin must be a number between 0 and 20.", "error")
            return redirect(url_for("assess"))
        if moisture_raw and (moisture_val is None or not 0 <= moisture_val <= 100):
            flash("Moisture must be a number between 0 and 100.", "error")
            return redirect(url_for("assess"))

        file = request.files.get("turmeric_image")
        if not file or not file.filename:
            flash("Please select a turmeric image.", "error")
            return redirect(url_for("assess"))
        if "." not in file.filename:
            flash("Upload PNG, JPG, JPEG or WEBP only.", "error")
            return redirect(url_for("assess"))
        ext = file.filename.rsplit(".", 1)[-1].lower()
        if ext not in ALLOWED:
            flash("Upload PNG, JPG, JPEG or WEBP only.", "error")
            return redirect(url_for("assess"))

        safe = secure_filename(file.filename)
        if not safe or "." not in safe:
            safe = f"upload.{ext}"
        filename = datetime.now().strftime("%Y%m%d%H%M%S%f") + "_" + safe
        path = ensure_upload_dir() / filename
        file.save(path)
        try:
            grade, note, yellow_pct = visual_assessment(path)
            image_data_url = make_preview_data_url(path)
        except Exception:
            path.unlink(missing_ok=True)
            flash("Could not read that image. Please upload a clear image.", "error")
            return redirect(url_for("assess"))
        try:
            low, high, modal, model_note = price_prediction(variety, grade, curcumin_val, moisture_val)
        except Exception:
            low, high, modal, model_note = (
                0,
                0,
                0,
                "Prediction unavailable. Check dataset configuration.",
            )
        with closing(db()) as con:
            with con:
                cur = con.execute(
                    """INSERT INTO assessments
                    (farmer_name,variety,image_name,visual_grade,visual_note,curcumin,moisture,created_at)
                    VALUES(?,?,?,?,?,?,?,?)""",
                    (
                        name,
                        variety,
                        filename,
                        grade,
                        note,
                        curcumin_val,
                        moisture_val,
                        datetime.now().isoformat(timespec="minutes"),
                    ),
                )
                assessment_id = cur.lastrowid
        return render_template(
            "assessment_result.html",
            name=name,
            variety=variety,
            filename=filename,
            image_data_url=image_data_url,
            grade=grade,
            note=note,
            yellow_pct=yellow_pct,
            curcumin=f"{curcumin_val:g}" if curcumin_val is not None else "Not provided",
            moisture=f"{moisture_val:g}" if moisture_val is not None else "Not provided",
            low=low,
            high=high,
            modal=modal,
            model_note=model_note,
            assessment_id=assessment_id,
        )
    return render_template("assess.html")


@app.route("/market")
def market():
    rows = get_market_rows()
    return render_template("market.html", rows=rows)


@app.route("/market/add", methods=["POST"])
def add_market():
    try:
        market_date = request.form.get("market_date", "").strip()
        datetime.strptime(market_date, "%Y-%m-%d")
        market_name = request.form.get("market", "Erode").strip() or "Erode"
        variety = request.form.get("variety", "").strip()
        if not variety:
            raise ValueError("Variety is required.")
        min_price = parse_positive_float(request.form.get("min_price"), "Min price")
        max_price = parse_positive_float(request.form.get("max_price"), "Max price")
        modal_price = parse_positive_float(request.form.get("modal_price"), "Modal price")
        if min_price > max_price or not min_price <= modal_price <= max_price:
            raise ValueError("Price values are inconsistent.")
        values = (market_date, market_name, variety, min_price, max_price, modal_price)
        with closing(db()) as con:
            with con:
                con.execute(
                    "INSERT INTO market_prices(market_date,market,variety,min_price,max_price,modal_price) VALUES(?,?,?,?,?,?)",
                    values,
                )
        flash("Market record added.", "success")
    except Exception as exc:
        flash(f"Could not add market record: {exc}", "error")
    return redirect(url_for("market"))


@app.route("/marketplace", methods=["GET", "POST"])
def marketplace():
    if request.method == "POST":
        try:
            farmer_name = request.form.get("farmer_name", "").strip()
            phone = request.form.get("phone", "").strip()
            variety = request.form.get("variety", "").strip()
            if not farmer_name or not phone or not variety:
                raise ValueError("Farmer name, phone, and variety are required.")
            quantity = parse_positive_float(request.form.get("quantity"), "Quantity")
            expected_price = parse_positive_float(request.form.get("expected_price"), "Expected price")
            notes = request.form.get("notes", "").strip()
            with closing(db()) as con:
                with con:
                    con.execute(
                        """INSERT INTO listings(farmer_name,phone,variety,quantity,expected_price,notes,created_at)
                        VALUES(?,?,?,?,?,?,?)""",
                        (
                            farmer_name,
                            phone,
                            variety,
                            quantity,
                            expected_price,
                            notes,
                            datetime.now().isoformat(timespec="minutes"),
                        ),
                    )
            flash("Your product listing has been published.", "success")
        except Exception as exc:
            flash(f"Could not publish listing: {exc}", "error")
        return redirect(url_for("marketplace"))
    with closing(db()) as con:
        listings = con.execute("SELECT * FROM listings ORDER BY id DESC").fetchall()
    return render_template("marketplace.html", listings=listings)


@app.route("/api/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        payload = {}
    question = str(payload.get("message", "")).strip()
    if not question:
        return jsonify({"reply": "Please type or speak a question."}), 400
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if api_key:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            prompt = (
                "You are a careful agricultural information assistant for turmeric farmers in Erode, Tamil Nadu. "
                "Reply simply in the user's language (Tamil or English). Never invent live market prices. "
                "State when information is general guidance and recommend lab testing for curcumin/moisture. "
                "Question: " + question
            )
            response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            return jsonify({"reply": response.text or "I could not generate a response."})
        except Exception:
            pass
    q = question.lower()
    if any(word in q for word in ["price", "விலை", "market"]):
        with closing(db()) as con:
            r = con.execute("SELECT * FROM market_prices ORDER BY market_date DESC, id DESC LIMIT 1").fetchone()
        if r:
            reply = (
                f"Latest stored demo record: {r['market']} {r['variety']} modal price "
                f"₹{r['modal_price']:,.0f}/quintal on {r['market_date']}. "
                "This is stored sample data, not a live quote. Verify today's price with the market."
            )
        else:
            reply = "No market price records are stored yet. Please add verified records from the Market Prices page."
    elif any(word in q for word in ["curcumin", "குர்குமின்"]):
        reply = "Curcumin is a key colouring compound in turmeric. A phone photo cannot measure its percentage reliably; use a laboratory test."
    elif any(word in q for word in ["moisture", "ஈரப்பதம்"]):
        reply = "Moisture should be measured with a calibrated moisture meter or laboratory method. Store dried turmeric in a clean, dry, ventilated place."
    else:
        reply = (
            "I can help with turmeric quality, curcumin testing, moisture, storage and Erode market information. "
            "Add GEMINI_API_KEY in .env for conversational GenAI answers. (தமிழிலும் கேட்கலாம்.)"
        )
    return jsonify({"reply": reply})


@app.route("/health")
def health():
    return jsonify({"status": "ok", "application": "Turmeric AI Assistant"})


if __name__ == "__main__":
    init_db()
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "1") == "1"
    app.run(debug=debug, host="127.0.0.1", port=port)
