"""Core logic: text extraction, Gemini summarization, and PDF report generation."""
import os
import io
import json
import re
import time
from collections import Counter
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

# Preferred order if available; the actual candidate list is discovered live from the API
# (see _discover_models) so deprecated/renamed models never hard-fail the pipeline.
PREFERRED_MODEL_ORDER = [
    "gemini-flash-latest", "gemini-2.5-flash", "gemini-2.0-flash",
    "gemini-pro-latest", "gemini-2.5-pro",
]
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


def _discover_models(client) -> list:
    """Ask the API which models this key can actually use for generateContent, ranked
    by our preference order, with any other discovered flash/pro models appended."""
    try:
        available = set()
        for m in client.models.list():
            name = m.name.replace("models/", "") if m.name else ""
            actions = getattr(m, "supported_actions", None) or []
            if name and "generateContent" in actions:
                available.add(name)
    except Exception:
        available = set()

    if not available:
        return list(PREFERRED_MODEL_ORDER)  # discovery failed -> fall back to static guesses

    ranked = [m for m in PREFERRED_MODEL_ORDER if m in available]
    extras = sorted(m for m in available if m not in ranked and ("flash" in m or "pro" in m))
    return ranked + extras


def summarize_transcript(transcript: str) -> dict:
    """Call Gemini to produce a structured JSON summary of the transcript.
    Tries every available Gemini model in order; if all fail, falls back to a local
    rule-based extractive summarizer so a report is always produced."""
    if not transcript or len(transcript.strip()) < 20:
        raise SummarizationError("Transcript text is empty or too short to summarize.")

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return _fallback_summarize(transcript, reason="GOOGLE_API_KEY is not set")

    client = genai.Client(api_key=api_key)
    prompt = _build_prompt(transcript)
    config = types.GenerateContentConfig(temperature=0.2, response_mime_type="application/json")
    candidates = _discover_models(client)

    response = None
    last_error = None
    for model in candidates:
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
                break  # non-retryable (e.g. 404 deprecated model), or exhausted -> next model
            except Exception as e:
                last_error = e
                break
        if response is not None:
            break

    if response is None:
        return _fallback_summarize(transcript, reason=str(last_error))

    try:
        raw = (response.text or "").strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw)
    except (json.JSONDecodeError, AttributeError) as e:
        return _fallback_summarize(transcript, reason=f"Gemini returned invalid JSON: {e}")

    for key in SECTIONS:
        data.setdefault(key, [] if key != "executive_summary" else "No summary available.")
    data.setdefault("title", "Meeting Minutes Summary")
    data["generated_by"] = "ai"
    return data


# ---------------------------------------------------------------------------
# Local fallback summarizer — zero external dependencies, always succeeds.
# Used only if no Gemini model is reachable, so the pipeline never dead-ends.
# ---------------------------------------------------------------------------
_STOPWORDS = set(
    "a an the and or but if then so to of in on for with at by from as is are was were "
    "be been being this that these those it its we our you your they their he she his her "
    "will would can could should shall may might not no do does did have has had i".split()
)
_ACTION_VERBS = r"(will|to|should|must|need(?:s)? to|going to|please|action|follow up|follow-up)"
_OWNER_RE = re.compile(r"^([A-Z][a-zA-Z]+)\s*[:\-–]")
_DEADLINE_RE = re.compile(
    r"\b(by|before|due|on)\s+((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\d{1,2}(?:st|nd|rd|th)?"
    r"(?:,?\s*\d{4})?|\d{1,2}/\d{1,2}(?:/\d{2,4})?|\d{4}-\d{2}-\d{2}|next\s+\w+|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday|end of (?:day|week|month|quarter))",
    re.IGNORECASE,
)
_DECISION_RE = re.compile(r"\b(decided|agreed|approved|confirmed|finalized|resolved)\b", re.IGNORECASE)
_RISK_RE = re.compile(r"\b(risk|concern|issue|blocker|delay|problem|challenge)\b", re.IGNORECASE)
_ACTION_RE = re.compile(_ACTION_VERBS, re.IGNORECASE)


def _split_sentences(text: str) -> list:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 8]


def _top_keywords(sentences: list, n: int = 8) -> set:
    words = re.findall(r"[a-zA-Z]{4,}", " ".join(sentences).lower())
    freq = Counter(w for w in words if w not in _STOPWORDS)
    return {w for w, _ in freq.most_common(n)}


def _score_sentence(sentence: str, keywords: set, position: int, total: int) -> float:
    words = set(re.findall(r"[a-zA-Z]{4,}", sentence.lower()))
    keyword_score = len(words & keywords)
    position_bonus = 1.0 if position < 3 or position >= total - 2 else 0.0
    length_penalty = 0.5 if len(sentence.split()) > 40 else 0.0
    return keyword_score + position_bonus - length_penalty


def _fallback_summarize(transcript: str, reason: str = "") -> dict:
    """Extractive, rule-based summary built with plain Python (no AI call). Always succeeds."""
    sentences = _split_sentences(transcript)
    if not sentences:
        sentences = [transcript.strip()[:300]]

    keywords = _top_keywords(sentences)
    scored = sorted(
        ((i, s, _score_sentence(s, keywords, i, len(sentences))) for i, s in enumerate(sentences)),
        key=lambda x: x[2], reverse=True,
    )
    top_sentences = [s for _, s, _ in sorted(scored[:5], key=lambda x: x[0])]
    executive_summary = " ".join(top_sentences) or "Automated fallback summary: unable to extract key sentences."

    action_items, key_decisions, risks, deadlines = [], [], [], []
    for s in sentences:
        if _ACTION_RE.search(s):
            owner_match = _OWNER_RE.match(s)
            owner = owner_match.group(1) if owner_match else "Unassigned"
            due_match = _DEADLINE_RE.search(s)
            action_items.append({"owner": owner, "task": s, "due": due_match.group(0) if due_match else "TBD"})
        if _DECISION_RE.search(s):
            key_decisions.append(s)
        if _RISK_RE.search(s):
            risks.append(s)
        due_match = _DEADLINE_RE.search(s)
        if due_match:
            deadlines.append({"item": s, "date": due_match.group(0)})

    return {
        "title": "Meeting Minutes Summary (Automated Fallback)",
        "executive_summary": executive_summary,
        "action_items": action_items[:15],
        "key_decisions": key_decisions[:15] or ["No explicit decisions detected by the automated summarizer."],
        "risks": risks[:15] or ["No explicit risks detected by the automated summarizer."],
        "deadlines": deadlines[:15],
        "generated_by": "fallback",
        "fallback_reason": reason,
    }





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
    is_fallback = summary.get("generated_by") == "fallback"
    subtitle = (
        "Automated Report (generated without AI — Gemini was unavailable)"
        if is_fallback else "AI-Generated Meeting Report"
    )
    story = [
        Paragraph(summary.get("title", "Meeting Minutes Summary"), styles["H1Corp"]),
        Paragraph(subtitle, styles["MetaCorp"]),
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
