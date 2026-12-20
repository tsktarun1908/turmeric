# Turmeric AI Assistant

A runnable Flask + SQLite student-project prototype for:
- Turmeric image colour screening (simple heuristic; not certified grading)
- Indicative price estimate using a Random Forest baseline
- Erode market-price record dashboard
- Farmer product listings
- Tamil/English agricultural chatbot (rule-based fallback; optional Gemini API)

## Requirements
- Python 3.10 or newer
- Internet only if you want to install packages or use Gemini API

## Run in Google Antigravity (Windows)
1. Extract `turmeric ai.zip` to a folder.
2. Open Google Antigravity.
3. Choose **New Project / Add Folder** and select the extracted `turmeric ai` folder.
4. Open the terminal in Antigravity (or use Windows PowerShell).
5. Run:

```powershell
py -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again. Or use Command Prompt:
```bat
.venv\\Scripts\\activate.bat
```

6. Open `http://127.0.0.1:5000` in your browser.
7. Stop the server with `Ctrl+C`.

## Run on macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python app.py
```

## Enable Gemini chatbot
1. Create a Gemini API key from Google AI Studio.
2. Open `.env` and set `GEMINI_API_KEY=your_key`.
3. Restart `python app.py`.
4. Without a key, the chatbot uses a small built-in fallback response set.

Never commit `.env` or expose your API key in frontend JavaScript.

## Important data and model limitations
- `data/market_prices.csv` contains illustrative sample rows, not official historical Erode prices.
- The app seeds SQLite with example prices on first run. Add verified records from the Market Prices page.
- The Random Forest is trained on a tiny demonstration dataset. It is not suitable for real buying/selling decisions. Replace the CSV with a substantial, clean, dated, verified dataset and validate on a time-based holdout before claiming accuracy.
- The image module only estimates a rough yellow/orange pixel proportion. Lighting, background, camera, polish and variety affect it. It does not measure curcumin, moisture, adulteration, contaminants or official turmeric grade.
- Curcumin and moisture inputs should come from a lab or calibrated instrument. Do not invent these measurements.
- Marketplace contact details are visible to visitors. This is a local demo; add authentication, consent, privacy controls and abuse prevention before public deployment.
- Add proper authentication, CSRF protection, input validation, rate limits, secure production configuration and HTTPS before deployment.

## Project structure
```
app.py
requirements.txt
.env.example
data/market_prices.csv
templates/
  base.html
  index.html
  assess.html
  assessment_result.html
  market.html
  marketplace.html
static/
  app.js
  style.css
  uploads/
```
