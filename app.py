import io
import json
import os
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types
from pypdf import PdfReader, PdfWriter
from docx import Document
from openpyxl import load_workbook

load_dotenv()
client = genai.Client()  # reads GEMINI_API_KEY from .env (or Render's environment)
MODEL = "gemini-3.5-flash-lite"
MAX_CHARS = 300_000  # most text sent to the AI in one request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB per upload

IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".webp": "image/webp", ".heic": "image/heic", ".heif": "image/heif"}
IMAGE_MIMES = set(IMAGE_TYPES.values())
READ_PROMPT = ("Transcribe all the text in this material accurately. For every picture, diagram, "
               "chart or table, add a short description in [square brackets] that includes its "
               "labels and numbers. Return plain text only, with no commentary.")


def ask(contents, as_json=False):
    config = types.GenerateContentConfig(response_mime_type="application/json") if as_json else None
    for attempt in range(3):  # retry briefly if the AI is busy or rate-limited
        try:
            return client.models.generate_content(model=MODEL, contents=contents, config=config).text
        except Exception as e:
            if attempt == 2 or not any(code in str(e) for code in ("429", "500", "503")):
                raise
            time.sleep(3 * (attempt + 1))


@app.errorhandler(413)
def too_big(e):
    return jsonify(error="File too large (limit is 25 MB)."), 413


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/summarize", methods=["POST"])
def summarize():
    notes = request.json.get("notes", "").strip()
    if not notes:
        return jsonify(error="Please paste some notes."), 400
    try:
        prompt = ("Summarize these study notes in clear bullet points, organized under short "
                  "headings:\n\n" + notes[:MAX_CHARS])
        return jsonify(summary=ask(prompt))
    except Exception as e:
        print("ERROR:", e)
        return jsonify(error="The AI is busy or unavailable. Try again shortly."), 500


@app.route("/flashcards", methods=["POST"])
def flashcards():
    body = request.json
    notes = body.get("notes", "").strip()
    if not notes:
        return jsonify(error="Please paste some notes."), 400
    try:
        count = max(1, min(int(body.get("count", 5)), 20))
    except (TypeError, ValueError):
        count = 5
    prompt = (f'Create {count} multiple-choice questions from these study notes. '
              'Return a JSON list of objects with: "question", "options" (exactly 4 strings), '
              '"answer_index" (0-3, the index of the one correct option), and "explanation" '
              '(one short sentence).\n\n' + notes[:MAX_CHARS])
    try:
        data = json.loads(ask(prompt, as_json=True))
        if isinstance(data, dict):  # the AI sometimes wraps the list in an object
            data = next(v for v in data.values() if isinstance(v, list))
        cards = []
        for c in data:
            opts, idx = c.get("options"), c.get("answer_index")
            if c.get("question") and isinstance(opts, list) and len(opts) == 4 \
                    and isinstance(idx, int) and 0 <= idx < 4:
                correct = opts[idx]
                random.shuffle(opts)  # so the right answer isn't always in the same spot
                cards.append({"question": c["question"], "options": opts,
                              "answer": opts.index(correct),
                              "explanation": c.get("explanation", "")})
        if not cards:
            raise ValueError("No valid questions returned")
        return jsonify(cards=cards[:count])
    except Exception as e:
        print("QUIZ ERROR:", repr(e))
        return jsonify(error="Couldn't make the quiz. Try again."), 500


# ---------- reading files ----------

def read_with_ai(data, mime):
    """Let Gemini read text AND describe pictures (also works on scans)."""
    if len(data) < 15 * 1024 * 1024:  # small enough to send directly: faster, no upload step
        return ask([types.Part.from_bytes(data=data, mime_type=mime), READ_PROMPT])
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(data)
    uploaded = None
    try:
        uploaded = client.files.upload(file=tmp.name, config=types.UploadFileConfig(mime_type=mime))
        while uploaded.state and uploaded.state.name == "PROCESSING":
            time.sleep(2)
            uploaded = client.files.get(name=uploaded.name)
        return ask([uploaded, READ_PROMPT])
    finally:
        os.remove(tmp.name)
        if uploaded:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass


def has_images(page):
    try:
        return len(page.images) > 0
    except Exception:
        return True  # if unsure, let the AI look at it


def read_pdf(data):
    reader = PdfReader(io.BytesIO(data))
    pages = reader.pages
    texts, need_ai = {}, []
    for i, page in enumerate(pages):
        t = (page.extract_text() or "").strip()
        if len(t) > 200 and not has_images(page):
            texts[i] = t       # plain text page: read locally, no AI needed
        else:
            need_ai.append(i)  # picture, diagram or scan: the AI reads this page

    batches = [need_ai[k:k + 10] for k in range(0, len(need_ai), 10)]
    payloads = []
    for batch in batches:
        writer = PdfWriter()
        for i in batch:
            writer.add_page(pages[i])
        buf = io.BytesIO()
        writer.write(buf)
        payloads.append(buf.getvalue())

    with ThreadPoolExecutor(3) as pool:  # read several batches at the same time
        outputs = list(pool.map(lambda d: read_with_ai(d, "application/pdf"), payloads))
    for batch, out in zip(batches, outputs):
        texts[batch[0]] = out  # keep the batch's output at its first page's position
    return "\n\n".join(texts[i] for i in sorted(texts))


def read_docx(data):
    doc = Document(io.BytesIO(data))
    lines = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        lines += [" | ".join(c.text for c in row.cells) for row in table.rows]
    text = "\n".join(lines).strip()
    pics = [r.target_part for r in doc.part.rels.values()
            if "image" in r.reltype and not r.is_external
            and r.target_part.content_type in IMAGE_MIMES
            and len(r.target_part.blob) > 5000][:10]  # skip tiny icons, cap at 10 pictures
    if pics:
        try:
            parts = [types.Part.from_bytes(data=p.blob, mime_type=p.content_type) for p in pics]
            text += "\n\n[Pictures in this document]\n" + ask(
                parts + ["Describe each picture, diagram or chart in order, including all "
                         "text, labels and numbers."])
        except Exception as e:
            print("PICTURE ERROR:", repr(e))  # keep the text even if the pictures fail
    return text


def read_xlsx(data):
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    out = []
    for ws in wb:
        out.append(f"## Sheet: {ws.title}")
        out += [" | ".join(str(c) for c in row if c is not None) for row in ws.iter_rows(values_only=True)]
    return "\n".join(out)


def extract_text(name, data):
    ext = os.path.splitext(name.lower())[1]
    if ext == ".pdf":
        return read_pdf(data)
    if ext == ".docx":
        return read_docx(data)
    if ext == ".xlsx":
        return read_xlsx(data)
    if ext in IMAGE_TYPES:
        return read_with_ai(data, IMAGE_TYPES[ext])
    if ext in (".txt", ".md", ".csv"):
        return data.decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Use PDF, DOCX, XLSX, TXT, CSV or an image "
                     "(for .doc, .xls or .ppt, save as .docx, .xlsx or PDF first).")


@app.route("/extract", methods=["POST"])
def extract():
    file = request.files.get("file")
    if not file:
        return jsonify(error="No file received."), 400
    try:
        text = extract_text(file.filename, file.read()).strip()
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        print("READ ERROR:", repr(e))
        if "429" in str(e):
            return jsonify(error="The AI is rate-limited. Wait a minute and try again."), 429
        return jsonify(error="Couldn't read that file. Try again."), 500
    if not text:
        return jsonify(error="No readable content found in that file."), 400
    return jsonify(text=text[:MAX_CHARS])


if __name__ == "__main__":
    app.run(debug=True)