"""Flask app: upload a meeting transcript, get back an AI-generated PDF summary."""
import os
import io
from flask import Flask, request, send_file, jsonify, render_template
from utils import extract_text, summarize_transcript, build_pdf, ExtractionError, SummarizationError

ALLOWED_EXT = {"pdf", "docx", "txt"}
MAX_CONTENT_LENGTH = 15 * 1024 * 1024  # 15 MB

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[-1].lower() in ALLOWED_EXT


def _process(file_storage):
    """Shared pipeline: validate -> extract -> summarize -> PDF bytes. Raises (msg, status)."""
    if not file_storage or file_storage.filename == "":
        raise ValueError("No file provided.")
    if not _allowed(file_storage.filename):
        raise ValueError("Unsupported file type. Use .pdf, .docx, or .txt.")

    data = file_storage.read()
    if not data:
        raise ValueError("Uploaded file is empty.")

    text = extract_text(file_storage.filename, data)
    if not text.strip():
        raise ValueError("No extractable text found in the file.")

    summary = summarize_transcript(text)
    return build_pdf(summary)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/summarize", methods=["POST"])
def summarize():
    """REST endpoint: multipart file upload -> returns generated PDF. Works with Zapier."""
    try:
        file_storage = request.files.get("file")
        pdf_bytes = _process(file_storage)
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name="meeting_minutes_summary.pdf",
        )
    except (ValueError, ExtractionError) as e:
        return jsonify({"error": str(e)}), 400
    except SummarizationError as e:
        return jsonify({"error": str(e)}), 502
    except Exception as e:
        return jsonify({"error": f"Unexpected server error: {e}"}), 500


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
