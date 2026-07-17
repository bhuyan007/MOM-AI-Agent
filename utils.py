"""Core logic: text extraction, Gemini summarization, and PDF report generation."""
import os
import io
import json
import time
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pypdf import PdfReader
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)

# Tried in order; each is retried with backoff, then we fall through to the next model.
MODEL_CANDIDATES = ["gemini-flash-latest", "gemini-2.5-flash"]
RETRYABLE_CODES = {429, 500, 503}
MAX_RETRIES_PER_MODEL = 3
BASE_BACKOFF_SECONDS = 2

SECTIONS = ["executive_summary", "action_items", "key_decisions", "risks", "deadlines"]

PALETTE = {
    "primary": HexColor("#1F3A5F"),   # deep navy
    "accent": HexColor("#2E86AB"),    # corporate blue
    "text": HexColor("#2B2B2B"),
    "muted": HexColor("#6B7280"),
    "row_alt": HexColor("#F2F5F8"),
    "border": HexColor("#D7DEE5"),
}


class ExtractionError(Exception):
    pass


class SummarizationError(Exception):
    pass


def extract_text(filename: str, data: bytes) -> str:
    """Extract raw text from a .pdf, .docx, or .txt file's bytes."""
    ext = filename.lower().rsplit(".", 1)[-1]
    try:
        if ext == "txt":
            return data.decode("utf-8", errors="ignore").strip()
        if ext == "docx":
            doc = Document(io.BytesIO(data))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()
        if ext == "pdf":
            reader = PdfReader(io.BytesIO(data))
            return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
        raise ExtractionError(f"Unsupported file type: .{ext}")
    except ExtractionError:
        raise
    except Exception as e:
        raise ExtractionError(f"Failed to extract text from {filename}: {e}") from e


def _build_prompt(transcript: str) -> str:
    return (
        "You are an expert corporate meeting-minutes analyst. Read the transcript below "
        "and produce a structured summary. Respond ONLY with valid JSON (no markdown fences, "
        "no preamble) matching exactly this schema:\n"
        "{\n"
        '  "title": "short meeting title",\n'
        '  "executive_summary": "2-4 sentence paragraph",\n'
        '  "action_items": [{"owner": "name or Unassigned", "task": "...", "due": "date or TBD"}],\n'
        '  "key_decisions": ["decision 1", "decision 2"],\n'
        '  "risks": ["risk 1", "risk 2"],\n'
        '  "deadlines": [{"item": "...", "date": "date or TBD"}]\n'
        "}\n"
        "If a section has no content, return an empty list (or empty string for executive_summary is not allowed; "
        'always write at least one sentence there). Transcript:\n\n' + transcript
    )


def summarize_transcript(transcript: str) -> dict:
    """Call Gemini Flash to produce a structured JSON summary of the transcript."""
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SummarizationError("GOOGLE_API_KEY environment variable is not set.")
    if not transcript or len(transcript.strip()) < 20:
        raise SummarizationError("Transcript text is empty or too short to summarize.")

    client = genai.Client(api_key=api_key)
    prompt = _build_prompt(transcript)
    config = types.GenerateContentConfig(temperature=0.2, response_mime_type="application/json")

    response = None
    last_error = None
    for model in MODEL_CANDIDATES:
        for attempt in range(1, MAX_RETRIES_PER_MODEL + 1):
            try:
                response = client.models.generate_content(model=model, contents=prompt, config=config)
                last_error = None
                break
            except APIError as e:
                last_error = e
                if e.code in RETRYABLE_CODES and attempt < MAX_RETRIES_PER_MODEL:
                    time.sleep(BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)))  # 2s, 4s, ...
                    continue
                break  # non-retryable, or out of attempts on this model -> try next model
            except Exception as e:
                last_error = e
                break
        if response is not None:
            break

    if response is None:
        raise SummarizationError(
            f"Gemini API call failed after retries across {MODEL_CANDIDATES}: {last_error}"
        ) from last_error

    raw = (response.text or "").strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SummarizationError(f"Gemini returned invalid JSON: {e}") from e

    for key in SECTIONS:
        data.setdefault(key, [] if key != "executive_summary" else "No summary available.")
    data.setdefault("title", "Meeting Minutes Summary")
    return data


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle("H1Corp", parent=ss["Heading1"], fontName="Helvetica-Bold",
                           fontSize=20, textColor=PALETTE["primary"], spaceAfter=4))
    ss.add(ParagraphStyle("H2Corp", parent=ss["Heading2"], fontName="Helvetica-Bold",
                           fontSize=13, textColor=PALETTE["primary"], spaceBefore=16, spaceAfter=8))
    ss.add(ParagraphStyle("BodyCorp", parent=ss["Normal"], fontName="Helvetica",
                           fontSize=10.5, textColor=PALETTE["text"], leading=15, alignment=TA_LEFT))
    ss.add(ParagraphStyle("MetaCorp", parent=ss["Normal"], fontName="Helvetica",
                           fontSize=9, textColor=PALETTE["muted"]))
    ss.add(ParagraphStyle("BulletCorp", parent=ss["Normal"], fontName="Helvetica",
                           fontSize=10.5, textColor=PALETTE["text"], leading=15,
                           leftIndent=14, bulletIndent=2))
    return ss


def _table(rows, col_widths, styles):
    header, *body = rows
    data = [[Paragraph(f"<b>{c}</b>", ParagraphStyle("th", parent=styles["BodyCorp"],
             textColor=HexColor("#FFFFFF"), fontSize=9.5)) for c in header]]
    for r in body:
        data.append([Paragraph(str(c), styles["BodyCorp"]) for c in r])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), PALETTE["primary"]),
        ("GRID", (0, 0), (-1, -1), 0.5, PALETTE["border"]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), PALETTE["row_alt"]))
    t.setStyle(TableStyle(style))
    return t


def build_pdf(summary: dict) -> bytes:
    """Render the structured summary into a professional corporate PDF, returned as bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=22 * mm, bottomMargin=18 * mm,
                             leftMargin=18 * mm, rightMargin=18 * mm)
    styles = _styles()
    story = [
        Paragraph(summary.get("title", "Meeting Minutes Summary"), styles["H1Corp"]),
        Paragraph("AI-Generated Meeting Report", styles["MetaCorp"]),
        Spacer(1, 8),
        HRFlowable(width="100%", thickness=1.2, color=PALETTE["accent"]),
        Spacer(1, 10),
        Paragraph("Executive Summary", styles["H2Corp"]),
        Paragraph(summary.get("executive_summary", ""), styles["BodyCorp"]),
    ]

    # Action Items table
    items = summary.get("action_items") or []
    story.append(Paragraph("Action Items", styles["H2Corp"]))
    if items:
        rows = [["Owner", "Task", "Due"]] + [
            [it.get("owner", "Unassigned"), it.get("task", ""), it.get("due", "TBD")] for it in items
        ]
        story.append(_table(rows, [35 * mm, 100 * mm, 30 * mm], styles))
    else:
        story.append(Paragraph("No action items identified.", styles["BodyCorp"]))

    # Key Decisions
    story.append(Paragraph("Key Decisions", styles["H2Corp"]))
    decisions = summary.get("key_decisions") or []
    if decisions:
        for d in decisions:
            story.append(Paragraph(f"&bull;&nbsp; {d}", styles["BulletCorp"]))
    else:
        story.append(Paragraph("No key decisions recorded.", styles["BodyCorp"]))

    # Risks
    story.append(Paragraph("Risks", styles["H2Corp"]))
    risks = summary.get("risks") or []
    if risks:
        for r in risks:
            story.append(Paragraph(f"&bull;&nbsp; {r}", styles["BulletCorp"]))
    else:
        story.append(Paragraph("No risks identified.", styles["BodyCorp"]))

    # Deadlines table
    deadlines = summary.get("deadlines") or []
    story.append(Paragraph("Deadlines", styles["H2Corp"]))
    if deadlines:
        rows = [["Item", "Date"]] + [[dl.get("item", ""), dl.get("date", "TBD")] for dl in deadlines]
        story.append(_table(rows, [130 * mm, 35 * mm], styles))
    else:
        story.append(Paragraph("No deadlines identified.", styles["BodyCorp"]))

    doc.build(story)
    return buf.getvalue()
