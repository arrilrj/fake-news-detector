"""Web app. Run with:  python app.py   then open http://127.0.0.1:5000"""
from flask import Flask, jsonify, render_template, request

from src.config import MIN_WORDS
from src.predict import predict

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    text, result, error = "", None, None
    if request.method == "POST":
        text = request.form.get("text", "")
        try:
            result = predict(text)
        except ValueError as exc:
            error = str(exc)
        except FileNotFoundError as exc:
            error = str(exc)
    return render_template("index.html", text=text, result=result, error=error, min_words=MIN_WORDS)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(predict(payload.get("text", "")))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503


if __name__ == "__main__":
    app.run(debug=True)
