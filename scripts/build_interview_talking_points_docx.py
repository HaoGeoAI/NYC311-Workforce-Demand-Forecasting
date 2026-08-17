from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "docs" / "interview"
OUTPUT_PATH = OUTPUT_DIR / "NYC311_Chase_Interview_Talking_Points.docx"

BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
INK = RGBColor(31, 31, 31)
MUTED = RGBColor(90, 90, 90)
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"
CAUTION = "FFF2CC"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_width(cell, width_inches: float) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(width_inches * 1440)))
    tc_w.set(qn("w:type"), "dxa")


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        tag = OxmlElement(f"w:{edge}")
        tag.set(qn("w:val"), "single")
        tag.set(qn("w:sz"), "4")
        tag.set(qn("w:space"), "0")
        tag.set(qn("w:color"), "D9E2F3")
        borders.append(tag)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    header_cells = table.rows[0].cells
    for idx, header in enumerate(headers):
        set_cell_width(header_cells[idx], widths[idx])
        set_cell_shading(header_cells[idx], LIGHT_GRAY)
        p = header_cells[idx].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(header)
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = INK
        header_cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    for row_values in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row_values):
            set_cell_width(cells[idx], widths[idx])
            cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cells[idx].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(value)
            run.font.size = Pt(9)
            run.font.color.rgb = INK
    doc.add_paragraph()


def add_bullet(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    if bold_prefix and text.startswith(bold_prefix):
        run = p.add_run(bold_prefix)
        run.bold = True
        p.add_run(text[len(bold_prefix) :])
    else:
        p.add_run(text)


def add_numbered(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.space_after = Pt(4)
    p.add_run(text)


def add_callout(doc: Document, title: str, body: str, fill: str = LIGHT_BLUE) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    cell = table.cell(0, 0)
    set_cell_width(cell, 6.35)
    set_cell_shading(cell, fill)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(title)
    run.bold = True
    run.font.color.rgb = DARK_BLUE
    run.font.size = Pt(10)
    p2 = cell.add_paragraph()
    p2.paragraph_format.space_after = Pt(0)
    p2.add_run(body).font.size = Pt(10)
    doc.add_paragraph()


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        run.font.color.rgb = BLUE if level <= 2 else DARK_BLUE


def setup_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for style_name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    for style_name in ["List Bullet", "List Number"]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style.font.size = Pt(11)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.167


def add_footer(doc: Document) -> None:
    section = doc.sections[0]
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("NYC311 Workforce Demand Forecasting | Interview Talking Points")
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED


def build_doc() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    setup_styles(doc)
    add_footer(doc)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title.paragraph_format.space_after = Pt(3)
    run = title.add_run("Interview Talking Points")
    run.font.size = Pt(24)
    run.font.bold = True
    run.font.color.rgb = DARK_BLUE

    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(10)
    r = subtitle.add_run("NYC311 Workforce Demand Forecasting Prototype for JPMorganChase Workforce Planning")
    r.font.size = Pt(12)
    r.font.color.rgb = MUTED

    add_callout(
        doc,
        "Core Positioning",
        "This is a public-data prototype that mirrors a Chase workforce planning problem: forecast service demand by time and location, evaluate model risk, and productionize the selected model for batch or API scoring.",
    )

    add_heading(doc, "1. Sixty-Second Project Pitch", 1)
    pitch = (
        "I built an end-to-end workforce demand forecasting prototype using NYC 311 service requests as a public-data proxy for operational demand. "
        "The model forecasts hourly request volume by borough, which is similar to forecasting contact volume, case volume, or branch workload in a financial-services operation. "
        "I started with data cleaning and EDA, created time-aware lag and rolling-demand features, compared business baselines with machine-learning models, selected LightGBM for accuracy and deployability, then promoted the notebook work into a production-style pipeline with batch scoring, API scoring, Docker support, and monitoring guidance. "
        "The final production artifact achieved about 14.17% WAPE and 0.918 R2 on the untouched holdout set."
    )
    doc.add_paragraph(pitch)

    add_heading(doc, "2. Why This Fits Chase Workforce Planning", 1)
    add_bullet(doc, "Forecasting demand is directly connected to staffing, scheduling, SLA protection, and customer experience.")
    add_bullet(doc, "The borough-hour setup maps naturally to planning by location, time, queue, channel, or operation team.")
    add_bullet(doc, "The project compares simple planning baselines against machine-learning models, which is important because business teams need to know whether the model improves over current rules.")
    add_bullet(doc, "The production pipeline shows I can move from analysis to reusable code, not only notebook exploration.")

    add_heading(doc, "3. Business Translation", 1)
    add_table(
        doc,
        ["Prototype Term", "Workforce Planning Meaning", "Chase Translation"],
        [
            ["request_count", "Hourly service demand", "Calls, claims, branch visits, cases, tickets"],
            ["borough", "Demand location segment", "Region, site, branch, queue, business unit"],
            ["lag features", "Recent workload memory", "Yesterday, last week, and recent volume patterns"],
            ["WAPE", "Total error as share of demand", "Easy-to-explain staffing forecast accuracy"],
            ["Peak underforecasting", "Understaffing risk", "SLA misses, wait time, backlog, customer friction"],
        ],
        [1.45, 2.25, 2.65],
    )

    add_heading(doc, "4. Evidence From EDA", 1)
    add_table(
        doc,
        ["Finding", "Result", "Interview Meaning"],
        [
            ["Largest borough demand", "Brooklyn 29.97%, Queens 24.22%", "Demand is spatially uneven, so one global forecast is not enough."],
            ["Largest channel", "Online 44.37%, Phone 25.48%, Mobile 22.28%", "Channel mix matters because different channels need different capacity."],
            ["Top request type", "Illegal Parking 15.74%", "Demand mix should influence skill groups and operational routing."],
            ["Strongest feature", "Lag 1 hour correlation 0.898", "Recent demand is highly predictive for short-term planning."],
        ],
        [1.55, 1.95, 2.85],
    )

    add_heading(doc, "5. Model Performance", 1)
    add_table(
        doc,
        ["Model", "MAE", "R2", "WAPE", "What To Say"],
        [
            ["Best baseline", "18.53", "0.754", "19.69%", "Strong simple baseline because demand has stable weekday-hour patterns."],
            ["Initial LightGBM", "13.59", "0.902", "14.45%", "Machine learning improves materially over planning rules."],
            ["Tuned LightGBM", "13.49", "0.903", "14.33%", "Tuning improves validation performance modestly."],
            ["Final production artifact", "12.45", "0.918", "14.17%", "Final holdout confirms the model generalizes well."],
        ],
        [1.55, 0.65, 0.55, 0.7, 2.9],
    )

    add_callout(
        doc,
        "Why LightGBM",
        "ExtraTrees had a slightly lower validation MAE in one advanced comparison, but the artifact was about 1 GB. LightGBM was selected because the performance was close while the model was much smaller, faster, and easier to deploy.",
    )

    add_heading(doc, "6. Limitation To Remember", 1)
    add_callout(
        doc,
        "Peak-Hour Underforecasting",
        "The model performs well overall, but high-demand periods are harder. For validation rows above 180 requests/hour, peak MAE was 30.84 and the model underforecasted 76.10% of those rows. In workforce planning, this matters because underforecasting can lead to understaffing, longer wait times, SLA misses, and backlog growth.",
        fill=CAUTION,
    )
    add_bullet(doc, "How to discuss it: I would not hide this limitation. I would turn it into the next modeling priority because the business cost of underforecasting is asymmetric.")
    add_bullet(doc, "Next improvement: add holiday, payday, weather, campaign, event, and operational calendar features.")
    add_bullet(doc, "Modeling improvement: use quantile forecasting, asymmetric loss, or a separate peak-demand model.")
    add_bullet(doc, "Operational improvement: show planners confidence intervals and high-risk peak alerts instead of one point forecast only.")

    add_heading(doc, "7. HR Screening Answers", 1)
    add_table(
        doc,
        ["Likely Question", "Strong Answer Direction"],
        [
            ["Tell me about yourself.", "I combine geospatial analytics, machine learning, and production thinking. This project shows how I translate messy operational data into a workforce planning forecast and deployable model."],
            ["Why this Chase role?", "The role sits at the intersection of forecasting, operations, and business decision support. I like that the work is not only model accuracy; it affects staffing, service levels, and customer experience."],
            ["Why are you a fit?", "My GIS background helps me reason about demand by location, while my ML background helps me build forecasting models and production pipelines. I can explain results to business stakeholders, not only technical audiences."],
            ["What is your strongest project example?", "Use this NYC311 project: data cleaning, EDA, time split, feature engineering, model comparison, LightGBM selection, final holdout, production API and batch scoring."],
            ["What is one limitation?", "Peak underforecasting. Explain the 76.10% peak underforecast rate and how you would address it with quantile forecasts and operational features."],
        ],
        [1.75, 4.6],
    )

    add_heading(doc, "8. Technical Deep-Dive Answers", 1)
    add_bullet(doc, "Why time-based split? Forecasting must respect time order. Random splits can leak future demand patterns into training.")
    add_bullet(doc, "Why WAPE? It is easier for operations teams to understand than only RMSE or R2 because it measures total absolute error divided by total demand.")
    add_bullet(doc, "Why lag features? Workforce demand has strong short-term and weekly seasonality, so last hour, yesterday, and last week are powerful predictors.")
    add_bullet(doc, "Why exclude same-hour channel counts? They would not be known at prediction time, so using them would create leakage.")
    add_bullet(doc, "How does forecast connect to staffing? Demand forecast multiplied by average handle time or processing time gives expected labor hours, which can feed staffing and scheduling optimization.")

    add_heading(doc, "9. Questions To Ask Tara", 1)
    add_numbered(doc, "How is workforce demand currently forecasted for this team: hourly, daily, weekly, or by planning cycle?")
    add_numbered(doc, "Which operational areas does this role support most: call centers, back-office operations, branch workforce, or cross-channel planning?")
    add_numbered(doc, "What are the most important success metrics for the team: forecast accuracy, staffing efficiency, SLA performance, or stakeholder adoption?")
    add_numbered(doc, "How does the team balance model automation with planner judgment and business overrides?")
    add_numbered(doc, "What tools and platforms does the team use for data science production and reporting?")

    add_heading(doc, "10. Closing Statement", 1)
    doc.add_paragraph(
        "What excites me about this role is that the modeling work has a clear operational purpose. A good forecast can help teams staff better, protect service levels, and improve customer experience. I am interested in roles where I can combine data science, geospatial thinking, and production-ready analytics to support real business decisions."
    )

    add_heading(doc, "Practice Checklist", 1)
    add_bullet(doc, "Be ready to explain request_count in one sentence.")
    add_bullet(doc, "Memorize the final result: MAE 12.45, R2 0.918, WAPE 14.17%.")
    add_bullet(doc, "Memorize the key limitation: 76.10% underforecast rate for high-demand validation rows.")
    add_bullet(doc, "Use business language first, then technical detail.")
    add_bullet(doc, "For HR, focus on fit, motivation, communication, and project ownership.")

    doc.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    build_doc()

