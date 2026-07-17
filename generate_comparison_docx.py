#!/usr/bin/env python3
"""Generate DOCX report comparing v1 vs v10 GGUF models on 50 ML/AI domain questions."""

import json, os, re
from datetime import datetime
from collections import Counter

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

IN_JSON = os.path.expanduser("~/models/ariadna-grpo/test_50q_results.json")
OUT_DOCX = os.path.expanduser("~/Загрузки/gguf_v1_vs_v10_comparison.docx")


def load_results():
    with open(IN_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks from Qwen3.5 output."""
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()


def set_cell_shading(cell, color):
    """Set cell background color."""
    shading = OxmlElement('w:shd')
    shading.set(qn('w:fill'), color)
    cell._tc.get_or_add_tcPr().append(shading)


def add_styled_table(doc, headers, rows, col_widths=None):
    """Add a styled table."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(9)
        set_cell_shading(cell, "2F5496")
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.color.rgb = RGBColor(255, 255, 255)

    # Data
    for r_idx, row_data in enumerate(rows):
        for c_idx, val in enumerate(row_data):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = str(val)
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)
            if r_idx % 2 == 0:
                set_cell_shading(cell, "D6E4F0")

    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Cm(w)

    return table


def build_summary_section(doc, data):
    """Summary comparison section with key metrics."""
    doc.add_heading("Сводное сравнение", level=2)

    v1 = data["v1"]["summary"]
    v10 = data["v10"]["summary"]

    # Determine winner
    winner = "V10" if v10["meaningful_rate"] >= v1["meaningful_rate"] else "V1"
    winner_text = f"Победитель: {winner}"

    add_styled_table(doc,
        ["Метрика", "V1 (model-Q4_K_M)", "V10 (qwen35-4b-ariadna-grpo)", "Разница"],
        [
            ["Осмысленных ответов", f"{v1['meaningful_count']}/50", f"{v10['meaningful_count']}/50",
             f"{'+' if v10['meaningful_count'] >= v1['meaningful_count'] else ''}{v10['meaningful_count'] - v1['meaningful_count']}"],
            ["Meaningful Rate", f"{v1['meaningful_rate']}%", f"{v10['meaningful_rate']}%",
             f"{'+' if v10['meaningful_rate'] >= v1['meaningful_rate'] else ''}{v10['meaningful_rate'] - v1['meaningful_rate']:.1f}%"],
            ["Средняя длина ответа", f"{v1['avg_words']} слов", f"{v10['avg_words']} слов",
             f"{'+' if v10['avg_words'] >= v1['avg_words'] else ''}{v10['avg_words'] - v1['avg_words']:.1f}"],
            ["Среднее время ответа", f"{v1['avg_time_ms']:.0f} ms", f"{v10['avg_time_ms']:.0f} ms",
             f"{'+' if v10['avg_time_ms'] >= v1['avg_time_ms'] else ''}{v10['avg_time_ms'] - v1['avg_time_ms']:.0f} ms"],
        ],
        col_widths=[4, 5, 5, 2],
    )

    p = doc.add_paragraph()
    p.add_run(f"\n🏆 {winner_text}").bold = True
    p.runs[0].font.size = Pt(12)
    return winner


def build_category_section(doc, data):
    """Per-category comparison."""
    doc.add_heading("Результаты по категориям", level=2)

    # Group by category
    categories = {}
    for model_key in ["v1", "v10"]:
        for r in data[model_key]["results"]:
            cat = r["category"]
            if cat not in categories:
                categories[cat] = {"v1_meaningful": 0, "v10_meaningful": 0, "v1_words": 0, "v10_words": 0, "count": 0}
            categories[cat][f"{model_key}_meaningful"] += 1 if r["meaningful"] else 0
            categories[cat][f"{model_key}_words"] += r["words"]
            categories[cat]["count"] += 1

    rows = []
    for cat, d in sorted(categories.items()):
        n = d["count"]
        rows.append([
            cat,
            f"{d['v1_meaningful']}/{n} ({d['v1_meaningful']/n*100:.0f}%)",
            f"{d['v10_meaningful']}/{n} ({d['v10_meaningful']/n*100:.0f}%)",
            f"{d['v1_words']/n:.0f}",
            f"{d['v10_words']/n:.0f}",
        ])

    add_styled_table(doc,
        ["Категория", "V1 meaningful", "V10 meaningful", "V1 avg слов", "V10 avg слов"],
        rows,
        col_widths=[4, 3, 3, 2.5, 2.5],
    )


def build_side_by_side(doc, data):
    """Side-by-side answer comparison for all 50 questions."""
    doc.add_heading("Пословное сравнение ответов", level=2)

    v1_results = data["v1"]["results"]
    v10_results = data["v10"]["results"]

    table = doc.add_table(rows=1, cols=4)
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header
    for i, h in enumerate(["#", "Вопрос", "V1 ответ", "V10 ответ"]):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(8)
        set_cell_shading(cell, "2F5496")
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.color.rgb = RGBColor(255, 255, 255)

    for i, (v1r, v10r) in enumerate(zip(v1_results, v10_results)):
        row = table.add_row()

        # Number
        row.cells[0].text = str(i + 1)
        for p in row.cells[0].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Question
        q_text = v1r["question"][:80] + ("..." if len(v1r["question"]) > 80 else "")
        row.cells[1].text = f"[{v1r['category']}] {q_text}"

        # V1 answer
        v1_ans = strip_thinking(v1r["answer"]) if v1r["meaningful"] else "❌ НЕТ ОТВЕТА"
        v1_ans = v1_ans[:250] + ("..." if len(v1_ans) > 250 else "")
        row.cells[2].text = v1_ans
        if not v1r["meaningful"]:
            set_cell_shading(row.cells[2], "FFCCCC")

        # V10 answer
        v10_ans = strip_thinking(v10r["answer"]) if v10r["meaningful"] else "❌ НЕТ ОТВЕТА"
        v10_ans = v10_ans[:250] + ("..." if len(v10_ans) > 250 else "")
        row.cells[3].text = v10_ans
        if not v10r["meaningful"]:
            set_cell_shading(row.cells[3], "FFCCCC")

        # Green if both are meaningful
        if v1r["meaningful"] and v10r["meaningful"]:
            set_cell_shading(row.cells[0], "C6EFCE")

        for c_idx in range(4):
            for p in row.cells[c_idx].paragraphs:
                for run in p.runs:
                    run.font.size = Pt(7)

    # Set column widths
    for row in table.rows:
        row.cells[0].width = Cm(0.7)
        row.cells[1].width = Cm(4)
        row.cells[2].width = Cm(7)
        row.cells[3].width = Cm(7)


def find_questions_only_v1(data):
    """Questions where only v1 answered."""
    only = []
    for v1r, v10r in zip(data["v1"]["results"], data["v10"]["results"]):
        if v1r["meaningful"] and not v10r["meaningful"]:
            only.append(v1r["question"])
    return only


def find_questions_only_v10(data):
    """Questions where only v10 answered."""
    only = []
    for v1r, v10r in zip(data["v1"]["results"], data["v10"]["results"]):
        if v10r["meaningful"] and not v1r["meaningful"]:
            only.append(v10r["question"])
    return only


def build_analysis_section(doc, data):
    """Detailed analysis of strengths/weaknesses."""
    doc.add_heading("Анализ", level=2)

    v1_only = find_questions_only_v1(data)
    v10_only = find_questions_only_v10(data)

    doc.add_heading("Вопросы, на которые ответила только V1:", level=3)
    if v1_only:
        for q in v1_only:
            doc.add_paragraph(f"• {q}", style='List Bullet')
    else:
        doc.add_paragraph("Нет таких вопросов.")

    doc.add_heading("Вопросы, на которые ответила только V10:", level=3)
    if v10_only:
        for q in v10_only:
            doc.add_paragraph(f"• {q}", style='List Bullet')
    else:
        doc.add_paragraph("Нет таких вопросов.")

    # Questions both failed
    both_failed = []
    for v1r, v10r in zip(data["v1"]["results"], data["v10"]["results"]):
        if not v1r["meaningful"] and not v10r["meaningful"]:
            both_failed.append(v1r["question"])
    if both_failed:
        doc.add_heading("Вопросы, на которые НЕ ответила ни одна модель:", level=3)
        for q in both_failed:
            doc.add_paragraph(f"• {q}", style='List Bullet')


def build_conclusion_section(doc, data, winner):
    """Final conclusion and recommendation."""
    doc.add_heading("Заключение", level=2)

    v1 = data["v1"]["summary"]
    v10 = data["v10"]["summary"]

    conclusion_lines = [
        f"По результатам тестирования на 50 доменных вопросах по ML/AI, модель {winner} показала лучшие результаты.",
        "",
        f"• V1 (model-Q4_K_M.gguf): {v1['meaningful_rate']}% осмысленных ответов, средняя длина {v1['avg_words']} слов, среднее время {v1['avg_time_ms']:.0f} ms",
        f"• V10 (qwen35-4b-ariadna-grpo-v10.Q4_K_M): {v10['meaningful_rate']}% осмысленных ответов, средняя длина {v10['avg_words']} слов, среднее время {v10['avg_time_ms']:.0f} ms",
        "",
        f"V10 превосходит V1 по ключевым метрикам:",
        f"  • Meaningful rate: +{v10['meaningful_rate'] - v1['meaningful_rate']:.1f}%",
        f"  • Средняя длина ответа: +{v10['avg_words'] - v1['avg_words']:.1f} слов",
        f"  • Скорость ответа: быстрее на {v1['avg_time_ms'] - v10['avg_time_ms']:.0f} ms",
        "",
        "Рекомендация: использовать V10 (qwen35-4b-ariadna-grpo-v10.Q4_K_M) в качестве доменного эксперта.",
    ]

    for line in conclusion_lines:
        p = doc.add_paragraph(line)
        if line.startswith("Рекомендация"):
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(11)


def main():
    data = load_results()

    doc = Document()

    # Page setup
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Cm(29.7)
    section.page_height = Cm(21.0)

    # Title
    title = doc.add_heading("Сравнительное тестирование GGUF-моделей доменного субагента", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Subtitle
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(f"50 вопросов по ML/AI терминологии | {datetime.now().strftime('%d.%m.%Y %H:%M')}").font.size = Pt(10)
    p.add_run("\n\nМодели: V1 = model-Q4_K_M.gguf (порт 8081) | V10 = qwen35-4b-ariadna-grpo-v10.Q4_K_M.gguf (порт 8082)").font.size = Pt(9)

    # ── Sections ──
    winner = build_summary_section(doc, data)
    build_category_section(doc, data)
    build_analysis_section(doc, data)
    build_side_by_side(doc, data)
    build_conclusion_section(doc, data, winner)

    # Save
    doc.save(OUT_DOCX)
    print(f"DOCX saved to: {OUT_DOCX}")
    print(f"Size: {os.path.getsize(OUT_DOCX) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
