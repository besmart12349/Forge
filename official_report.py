"""Forge-issued, tamper-evident benchmark report PDF generation.

The digest detects changes to the report payload; it is not a third-party
signature, leaderboard verification, or external certification.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def ensure_install_tag(data_dir: Path) -> str:
    """Return a stable, anonymous local Forge installation tag."""
    identity_path = Path(data_dir) / "forge_identity.json"
    try:
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        tag = str(identity.get("user_tag", ""))
        if tag.startswith("FGU-") and len(tag) == 16:
            return tag
    except (OSError, ValueError, TypeError):
        pass
    tag = "FGU-" + uuid.uuid4().hex[:12].upper()
    identity_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = identity_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps({"user_tag": tag, "created_at": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    temp_path.replace(identity_path)
    return tag


def report_digest(
    record: dict[str, Any], user_tag: str, forge_version: str,
    report_id: str = "", generated_at: str = "",
) -> str:
    payload = {
        "schema": "forge-benchmark-report-v1",
        "forge_version": forge_version,
        "user_tag": user_tag,
        "report_id": report_id,
        "generated_at": generated_at,
        "record": record,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _safe(value: Any, fallback: str = "—") -> str:
    if value is None or value == "":
        return fallback
    return str(value)


def build_official_report(
    record: dict[str, Any],
    output_path: Path,
    logo_path: Path,
    user_tag: str,
    forge_version: str,
) -> dict[str, str]:
    """Render a Forge-branded PDF and return report ID, digest and timestamp."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
    )

    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report_id = "FGR-" + uuid.uuid4().hex[:12].upper()
    digest = report_digest(record, user_tag, forge_version, report_id, generated_at)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ForgeTitle", parent=styles["Title"], fontName="Helvetica-Bold",
                              fontSize=19, leading=23, alignment=TA_LEFT, textColor=colors.HexColor("#17191b"),
                              spaceAfter=3))
    styles.add(ParagraphStyle(name="ForgeSub", parent=styles["Normal"], fontSize=8, leading=11,
                              textColor=colors.HexColor("#62676b"), spaceAfter=9))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], fontSize=10, leading=13,
                              textColor=colors.HexColor("#17191b"), spaceBefore=12, spaceAfter=6))
    styles.add(ParagraphStyle(name="Tiny", parent=styles["Normal"], fontSize=7, leading=9,
                              textColor=colors.HexColor("#555b60")))
    styles.add(ParagraphStyle(name="Cell", parent=styles["Normal"], fontSize=7, leading=9))
    styles.add(ParagraphStyle(name="SealText", parent=styles["Normal"], fontName="Helvetica-Bold",
                              fontSize=7, leading=9, alignment=TA_CENTER, textColor=colors.HexColor("#30363b")))

    class ReportDocTemplate(SimpleDocTemplate):
        pass

    def draw_page(canvas, doc):
        canvas.saveState()
        width, height = A4
        canvas.setStrokeColor(colors.HexColor("#c9ced1"))
        canvas.setLineWidth(0.45)
        canvas.line(18 * mm, 15 * mm, width - 18 * mm, 15 * mm)
        canvas.setFont("Helvetica", 6.5)
        canvas.setFillColor(colors.HexColor("#666d72"))
        canvas.drawString(18 * mm, 10.5 * mm, "FORGE · OFFICIAL BENCHMARK SCORE REPORT · FORGE-ISSUED RECORD")
        canvas.drawRightString(width - 18 * mm, 10.5 * mm, f"{report_id} · PAGE {doc.page}")
        # Compact visual seal. The SHA-256 digest below is the integrity check;
        # the seal is branding, not a digital signature or external certification.
        cx, cy = width - 31 * mm, height - 24 * mm
        canvas.setStrokeColor(colors.HexColor("#4b555c"))
        canvas.setLineWidth(1.0)
        canvas.circle(cx, cy, 10 * mm, stroke=1, fill=0)
        canvas.setLineWidth(0.45)
        canvas.circle(cx, cy, 8.1 * mm, stroke=1, fill=0)
        canvas.setFont("Helvetica-Bold", 5.8)
        canvas.setFillColor(colors.HexColor("#30363b"))
        canvas.drawCentredString(cx, cy + 1.2 * mm, "FORGE")
        canvas.setFont("Helvetica", 4.8)
        canvas.drawCentredString(cx, cy - 1.5 * mm, "DATA SEALED")
        canvas.restoreState()

    doc = ReportDocTemplate(
        str(output_path), pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=30 * mm, bottomMargin=21 * mm,
        title=f"Forge Official Benchmark Score Report {report_id}",
        author="Forge by Persistent",
        subject="Forge-issued benchmark evaluation record",
        keywords=f"Forge, benchmark, score report, {report_id}, SHA-256",
    )
    story = []
    if Path(logo_path).is_file():
        logo = Image(str(logo_path), width=34 * mm, height=18 * mm, kind="proportional")
        logo.hAlign = "LEFT"
        story.extend([logo, Spacer(1, 4 * mm)])
    story.extend([
        Paragraph("OFFICIAL BENCHMARK SCORE REPORT", styles["ForgeTitle"]),
        Paragraph("Forge-issued evaluation record · reproducible run metadata · integrity digest", styles["ForgeSub"]),
    ])

    result = record.get("results") if isinstance(record.get("results"), dict) else record
    benchmarks = result.get("benchmarks") if isinstance(result.get("benchmarks"), list) else None
    run_time = _safe(record.get("finished_at") or result.get("finished_at") or record.get("created_at"))
    model = _safe(record.get("model_label") or record.get("model") or result.get("model"))
    runtime = _safe(record.get("runtime") or result.get("runtime"))
    metadata = [
        ["Forge", "Forge by Persistent", "Forge version", forge_version],
        ["Report ID", report_id, "Run ID", _safe(record.get("id"))],
        ["User ID tag", user_tag, "Generated (UTC)", generated_at],
        ["Run timestamp", run_time, "Status", _safe(record.get("status"))],
        ["Model", model, "Runtime", runtime],
        ["Suite / benchmark", _safe(record.get("name") or record.get("benchmark")), "Reasoning", _safe(record.get("reasoning_effort") or result.get("reasoning_effort"))],
    ]
    meta_table = Table(metadata, colWidths=[25 * mm, 62 * mm, 25 * mm, 62 * mm])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef0f1")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eef0f1")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#202428")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("LEADING", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d7dbde")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([Paragraph("REPORT IDENTIFICATION", styles["Section"]), meta_table])

    rows = [["Benchmark", "Official metric", "Score", "Correct / scored", "95% CI", "Status"]]
    source_items = benchmarks if benchmarks is not None else [result]
    for item in source_items:
        if not isinstance(item, dict):
            continue
        score = item.get("score")
        score_text = f"{float(score):.2f}%" if isinstance(score, (int, float)) else "Not scored"
        correct = item.get("correct")
        scored = item.get("scored_total", item.get("total"))
        count_text = f"{_safe(correct, '—')} / {_safe(scored, '—')}"
        low, high = item.get("ci95_low"), item.get("ci95_high")
        ci = f"{float(low):.2f}–{float(high):.2f}%" if isinstance(low, (int, float)) and isinstance(high, (int, float)) else "—"
        rows.append([
            Paragraph(_safe(item.get("name") or item.get("benchmark")), styles["Cell"]),
            Paragraph(_safe(item.get("metric")), styles["Cell"]),
            score_text, count_text, ci, _safe(item.get("status") or record.get("status")),
        ])
    if len(rows) == 1:
        rows.append(["No benchmark result", "—", "—", "—", "—", "—"])
    scores_table = Table(rows, repeatRows=1, colWidths=[38 * mm, 44 * mm, 20 * mm, 28 * mm, 25 * mm, 19 * mm])
    scores_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#242a2f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.6),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d7dbde")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f6f6")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([Paragraph("OFFICIAL SCORE REPORT", styles["Section"]), scores_table])

    ci_low, ci_high = result.get("ci95_low"), result.get("ci95_high")
    if benchmarks is None:
        summary_lines = [
            f"Dataset: {_safe(result.get('dataset'))}",
            f"Split: {_safe(result.get('split'))} · Metric: {_safe(result.get('metric'))}",
            f"Sample coverage: {_safe(result.get('coverage_rate'))}% · Requested samples: {_safe(result.get('requested_samples') or record.get('max_samples'))}",
            f"95% confidence interval: {_safe(ci_low)} to {_safe(ci_high)}",
        ]
    else:
        summary_lines = [
            f"Benchmarks completed: {_safe(result.get('completed'))} · Failed: {_safe(result.get('failed'))}",
            f"Suite duration: {_safe(result.get('duration_seconds'))} seconds",
            "Scores are reported separately by benchmark; no cross-benchmark aggregate is calculated because metrics and task distributions differ.",
        ]
    story.append(Paragraph("RUN SUMMARY", styles["Section"]))
    story.extend(Paragraph(line, styles["Normal"]) for line in summary_lines)
    story.append(Spacer(1, 3 * mm))

    warnings = []
    for item in source_items:
        if isinstance(item, dict):
            warnings.extend(item.get("warnings") or [])
            if item.get("error"):
                warnings.append(str(item["error"]))
    warnings.extend(record.get("warnings") or [])
    if warnings:
        story.append(Paragraph("LIMITATIONS & WARNINGS", styles["Section"]))
        for warning in dict.fromkeys(str(x) for x in warnings):
            story.append(Paragraph("• " + warning.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), styles["Tiny"]))
            story.append(Spacer(1, 1.5 * mm))

    story.extend([
        Paragraph("METHODOLOGY & STATUS", styles["Section"]),
        Paragraph(
            "This report records the benchmark runs and scores produced by this Forge installation. "
            "A Forge-issued report is not an endorsement, official leaderboard submission, independent audit, "
            "or third-party certification. Where Forge uses a supported subset, local grader, sampled split, "
            "or modified execution harness, the result is labeled accordingly and must not be represented as "
            "the benchmark's full official leaderboard score. Failed or unscored tasks are not silently converted "
            "to correct answers. Confidence intervals are shown only when supplied by the evaluator.",
            styles["Tiny"],
        ),
        Spacer(1, 4 * mm),
        Paragraph("FORGE META-CODED DATA SEAL", styles["Section"]),
        Paragraph(f"FGR/1 · {report_id} · USER/{user_tag} · VERSION/{forge_version}", styles["Tiny"]),
        Paragraph(f"SHA-256/{digest}", styles["Tiny"]),
        Paragraph(f"UTC/{generated_at}", styles["Tiny"]),
        Spacer(1, 2 * mm),
        Paragraph(
            "Integrity note: the SHA-256 digest binds the report payload to this report ID, user tag, and Forge version. "
            "It can be independently recomputed from the underlying evaluation record. It is a tamper-evident checksum, "
            "not a private-key digital signature.",
            styles["Tiny"],
        ),
    ])
    doc.build(story, onFirstPage=draw_page, onLaterPages=draw_page)
    return {"report_id": report_id, "sha256": digest, "generated_at": generated_at, "path": str(output_path)}
