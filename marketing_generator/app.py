"""
Streamlit front-end for the 5-agent marketing strategy pipeline.
Run with: streamlit run app.py
"""
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st

# ── Page config — MUST be the first Streamlit call ───────────────────────────
st.set_page_config(
    page_title="AI Marketing Strategy Generator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── All other imports AFTER page config ──────────────────────────────────────
from crewai import Crew, Process

from agents.analyst import build_analyst
from agents.audience import build_audience
from agents.content import build_content, evaluate_and_save
from agents.researcher import build_researcher
from agents.strategist import build_strategist
from export_pdf import export_strategy_pdf
from tasks.task_definitions import (
    analyst_task,
    audience_task,
    content_task,
    research_task,
    strategist_task,
)
from tools.confidence_scorer import generate_confidence_report
from tools.memory_store import format_memory_context, get_similar_runs, save_run

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# ── Utility helpers ───────────────────────────────────────────────────────────

def _load(filename: str) -> str:
    p = OUTPUT_DIR / filename
    return p.read_text(encoding="utf-8").strip() if p.exists() else ""


def _save(filename: str, text: str) -> None:
    (OUTPUT_DIR / filename).write_text(text, encoding="utf-8")


def _kickoff(agents, tasks) -> str:
    crew = Crew(agents=agents, tasks=tasks, process=Process.sequential, verbose=False)
    return str(crew.kickoff())


def _check_ollama() -> bool:
    """Return True if Ollama is reachable at localhost:11434."""
    try:
        import urllib.request
        urllib.request.urlopen("http://localhost:11434", timeout=3)
        return True
    except Exception:
        return False


def _memory_count() -> int:
    """Return total number of past pipeline runs stored in memory.db."""
    try:
        db = OUTPUT_DIR / "memory.db"
        if not db.exists():
            return 0
        conn = sqlite3.connect(str(db))
        n = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        conn.close()
        return n
    except Exception:
        return 0


def _load_entities() -> dict:
    """Load entities.json and filter out scraped garbage (non-ASCII, UI labels)."""
    p = OUTPUT_DIR / "entities.json"
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {
        key: [
            v for v in (values or [])
            if isinstance(v, str)
            and v.replace(" ", "").isascii()
            and 2 <= len(v) <= 30
            and re.match(r"^[A-Za-z]", v)
        ]
        for key, values in raw.items()
    }


def _parse_confidence(text: str) -> tuple[list[dict], int]:
    """Parse confidence_report.txt → (agent_rows, overall_score)."""
    agents, overall = [], 0
    for line in text.splitlines():
        m = re.match(r"\s+Agent \d+ (\w+):\s+(\d+)/100 - (\w+)", line)
        if m:
            agents.append({"name": m.group(1), "score": int(m.group(2)), "label": m.group(3)})
        m2 = re.search(r"Overall Pipeline:\s+(\d+)/100", line)
        if m2:
            overall = int(m2.group(1))
    return agents, overall


def _score_emoji(label: str) -> str:
    return {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(label, "⚪")


def _score_label(score: int) -> str:
    return "High" if score >= 75 else ("Medium" if score >= 50 else "Low")


# ── Tab renderer ──────────────────────────────────────────────────────────────

def _render_tabs(live_results: dict) -> None:
    """
    Render all 7 result tabs.
    live_results: dict populated during the current run (may be empty for historical view).
    Falls back to reading output files for any missing key.
    """

    def _text(key: str, filename: str) -> str:
        return live_results.get(key) or _load(filename) or ""

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🔍 Research",
        "🏷️ Entities",
        "📊 Analysis",
        "👥 Audience",
        "✍️ Content",
        "🧠 Strategy",
        "📈 Confidence",
    ])

    # ── Tab 1: Research ───────────────────────────────────────────────────────
    with tab1:
        st.subheader("Market Research")
        text = _text("research", "research_result.txt")
        st.text_area(
            "research_output", text or "_No data yet._",
            height=420, disabled=True, label_visibility="collapsed",
        )

    # ── Tab 2: Entities ───────────────────────────────────────────────────────
    with tab2:
        st.subheader("Extracted Entities")
        st.caption("Entities are extracted from scraped web content during research. "
                   "Non-ASCII or UI-label garbage is filtered out automatically.")
        entities = _load_entities()
        sections = {
            "competitors": "🏢 Competitors",
            "locations":   "📍 Locations",
            "money":       "💰 Financials",
            "products":    "📦 Products",
            "dates":       "📅 Dates",
        }
        has_any = False
        for key, label in sections.items():
            items = entities.get(key, [])
            if items:
                has_any = True
                st.markdown(f"**{label}**")
                cols = st.columns(min(len(items), 5))
                for i, item in enumerate(items):
                    cols[i % len(cols)].info(item)
                st.write("")
        if not has_any:
            st.info("No clean entities extracted yet. Run the pipeline to populate this tab.")

    # ── Tab 3: Analysis ───────────────────────────────────────────────────────
    with tab3:
        st.subheader("Competitive Analysis (SWOT)")
        text = _text("analyst", "analyst_result.txt")
        st.text_area(
            "analyst_output", text or "_No data yet._",
            height=420, disabled=True, label_visibility="collapsed",
        )

    # ── Tab 4: Audience ───────────────────────────────────────────────────────
    with tab4:
        st.subheader("Audience Personas")
        text = _text("audience", "audience_result.txt")
        st.text_area(
            "audience_output", text or "_No data yet._",
            height=420, disabled=True, label_visibility="collapsed",
        )

    # ── Tab 5: Content ────────────────────────────────────────────────────────
    with tab5:
        st.subheader("Marketing Content")
        text = _text("content", "content_result.txt")
        st.text_area(
            "content_output", text or "_No data yet._",
            height=350, disabled=True, label_visibility="collapsed",
        )
        quality = _load("content_quality_report.txt")
        if quality:
            st.divider()
            st.subheader("Content Quality Report")
            st.code(quality, language=None)

    # ── Tab 6: Strategy ───────────────────────────────────────────────────────
    with tab6:
        st.subheader("Full Marketing Strategy")
        text = _text("strategy", "strategy_result.txt")
        st.text_area(
            "strategy_output", text or "_No data yet._",
            height=420, disabled=True, label_visibility="collapsed",
        )

    # ── Tab 7: Confidence ─────────────────────────────────────────────────────
    with tab7:
        st.subheader("Pipeline Confidence Scores")
        conf_text = _load("confidence_report.txt")
        if conf_text:
            agents, overall = _parse_confidence(conf_text)
            label = _score_label(overall)

            # Overall score banner
            ov_col, badge_col = st.columns([3, 1])
            with ov_col:
                st.progress(
                    overall / 100,
                    text=f"**Overall Pipeline Score: {overall}/100**",
                )
            with badge_col:
                st.metric("Overall", f"{overall}/100", f"{_score_emoji(label)} {label}")

            st.divider()

            # Per-agent rows
            for i, agent in enumerate(agents, 1):
                a1, a2, a3 = st.columns([3, 1, 1])
                with a1:
                    st.progress(
                        agent["score"] / 100,
                        text=f"Agent {i}: {agent['name']}",
                    )
                with a2:
                    st.metric("Score", f"{agent['score']}/100")
                with a3:
                    st.metric(
                        "Rating",
                        f"{_score_emoji(agent['label'])} {agent['label']}",
                    )
        else:
            st.info("Confidence report not available. Run the pipeline first.")

    # ── PDF download ──────────────────────────────────────────────────────────
    st.divider()
    pdf_path = OUTPUT_DIR / "marketing_strategy.pdf"
    if pdf_path.exists():
        pdf_bytes = pdf_path.read_bytes()
        st.download_button(
            label="📄 Download Full PDF Report",
            data=pdf_bytes,
            file_name="marketing_strategy.pdf",
            mime="application/pdf",
            type="primary",
        )
    else:
        st.button("📄 Download PDF Report", disabled=True)
        st.caption("PDF will be available after the pipeline completes.")


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ AI Strategy Generator")
    st.markdown("5-agent local pipeline · no paid APIs")
    st.divider()

    # Ollama health check
    ollama_ok = _check_ollama()
    if ollama_ok:
        st.success("Ollama running", icon="✅")
    else:
        st.error("Ollama not detected at localhost:11434", icon="❌")
        with st.expander("How to fix"):
            st.markdown("**Start Ollama:**")
            st.code("ollama serve", language="bash")
            st.markdown("**Pull the model (first time only):**")
            st.code("ollama pull phi3:latest", language="bash")

    st.divider()

    company_input = st.text_input(
        "📌 Company / Product / Business Idea *",
        placeholder="e.g. a productivity app for university students",
    )
    region = st.text_input(
        "🌍 Target Region",
        placeholder="e.g. Egypt, Middle East  (optional)",
    )
    budget = st.text_input(
        "💰 Budget Range",
        placeholder="e.g. $500/month  (optional)",
    )

    st.divider()

    generate_btn = st.button(
        "🚀 Generate Strategy",
        use_container_width=True,
        type="primary",
        disabled=not (bool(company_input.strip()) and ollama_ok),
    )

    # Past-run count (live from SQLite)
    run_count = _memory_count()
    if run_count:
        noun = "analysis" if run_count == 1 else "analyses"
        st.caption(f"📚 {run_count} past {noun} stored in memory")
    else:
        st.caption("📚 No past analyses yet")

    st.divider()
    st.caption("🤖 phi3:latest · Ollama · fully local")


# ── Page header (always visible) ──────────────────────────────────────────────

st.title("📈 AI Marketing Strategy Generator")
st.markdown(
    "Enter your business idea in the sidebar and let **5 specialised AI agents** "
    "research the market, analyse competitors, build audience personas, craft "
    "marketing copy, and synthesise a complete 90-day strategy — "
    "all running **locally** on your machine with no paid APIs."
)
st.divider()


# ── Main logic ────────────────────────────────────────────────────────────────

if generate_btn:
    if not company_input.strip():
        st.error("Please enter a company or product description.")
        st.stop()

    # Build enriched input from optional fields
    full_input = company_input.strip()
    if region.strip():
        full_input += f", targeting {region.strip()}"
    if budget.strip():
        full_input += f", with a marketing budget of {budget.strip()}"

    results: dict[str, str] = {}
    error_msg = ""
    overall_score = 0.0

    st.subheader("⏳ Running Agents")

    # Memory context — inject past similar analyses into Agent 1
    past_runs = get_similar_runs(full_input)
    memory_context = format_memory_context(past_runs) if past_runs else ""
    if past_runs:
        noun = "analysis" if len(past_runs) == 1 else "analyses"
        st.info(
            f"💾 Found **{len(past_runs)}** similar past {noun} in memory "
            "— injecting as context for Agent 1."
        )

    # ── Agent 1: Researcher ───────────────────────────────────────────────────
    with st.status("🔍 Agent 1: Researching market...", expanded=True) as s1:
        st.write("Searching for competitors, trends, and market signals...")
        try:
            results["research"] = _kickoff(
                [build_researcher()],
                [research_task(full_input, memory_context=memory_context)],
            )
            _save("research_result.txt", results["research"])
            s1.update(label="✅ Agent 1: Research complete", state="complete", expanded=False)
        except BaseException as exc:
            s1.update(label="❌ Agent 1: Research failed", state="error")
            error_msg = f"**Agent 1 (Researcher) failed — {type(exc).__name__}:** {exc}"

    # ── Agent 2: Analyst ──────────────────────────────────────────────────────
    if not error_msg:
        with st.status("📊 Agent 2: Analyzing competitors...", expanded=True) as s2:
            st.write("Running SWOT analysis and identifying market gaps...")
            try:
                results["analyst"] = _kickoff(
                    [build_analyst()],
                    [analyst_task(results["research"])],
                )
                _save("analyst_result.txt", results["analyst"])
                s2.update(label="✅ Agent 2: Analysis complete", state="complete", expanded=False)
            except BaseException as exc:
                s2.update(label="❌ Agent 2: Analysis failed", state="error")
                error_msg = f"**Agent 2 (Analyst) failed — {type(exc).__name__}:** {exc}"

    # ── Agent 3: Audience ─────────────────────────────────────────────────────
    if not error_msg:
        with st.status("👥 Agent 3: Building personas...", expanded=True) as s3:
            st.write("Creating detailed buyer personas from the market analysis...")
            try:
                results["audience"] = _kickoff(
                    [build_audience()],
                    [audience_task(results["analyst"])],
                )
                _save("audience_result.txt", results["audience"])
                s3.update(label="✅ Agent 3: Personas complete", state="complete", expanded=False)
            except BaseException as exc:
                s3.update(label="❌ Agent 3: Personas failed", state="error")
                error_msg = f"**Agent 3 (Audience) failed — {type(exc).__name__}:** {exc}"

    # ── Agent 4: Content ──────────────────────────────────────────────────────
    if not error_msg:
        with st.status("✍️ Agent 4: Generating content...", expanded=True) as s4:
            st.write("Writing slogans, ad copy, hooks, and email subject lines...")
            try:
                results["content"] = _kickoff(
                    [build_content()],
                    [content_task(results["audience"])],
                )
                _save("content_result.txt", results["content"])
                # Sentiment + keyword quality evaluation (non-critical)
                try:
                    evaluate_and_save(results["content"])
                except Exception:
                    pass
                s4.update(label="✅ Agent 4: Content complete", state="complete", expanded=False)
            except BaseException as exc:
                s4.update(label="❌ Agent 4: Content failed", state="error")
                error_msg = f"**Agent 4 (Content) failed — {type(exc).__name__}:** {exc}"

    # ── Agent 5: Strategist ───────────────────────────────────────────────────
    if not error_msg:
        with st.status("🧠 Agent 5: Writing strategy...", expanded=True) as s5:
            st.write("Building your complete 90-day marketing strategy...")
            try:
                combined = (
                    "RESEARCH:\n" + results["research"][:250] + "\n\n"
                    "ANALYSIS:\n" + results["analyst"][:350]  + "\n\n"
                    "PERSONAS:\n" + results["audience"][:300] + "\n\n"
                    "CONTENT:\n"  + results["content"][:300]
                )
                results["strategy"] = _kickoff(
                    [build_strategist()],
                    [strategist_task(combined)],
                )
                _save("strategy_result.txt", results["strategy"])
                s5.update(label="✅ Agent 5: Strategy complete", state="complete", expanded=False)
            except BaseException as exc:
                s5.update(label="❌ Agent 5: Strategy failed", state="error")
                error_msg = f"**Agent 5 (Strategist) failed — {type(exc).__name__}:** {exc}"

    # ── Confidence scoring ────────────────────────────────────────────────────
    if not error_msg:
        with st.status("📊 Scoring confidence...", expanded=True) as s6:
            st.write("Evaluating output quality across all 5 agents...")
            try:
                conf_report = generate_confidence_report()
                _save("confidence_report.txt", conf_report)
                m = re.search(r"Overall Pipeline:\s+(\d+)/100", conf_report)
                overall_score = float(m.group(1)) if m else 0.0
                save_run(full_input, results.get("research", ""), overall_score)
                label = _score_label(int(overall_score))
                s6.update(
                    label=f"📊 Confidence scored: {overall_score:.0f}/100 — {label}",
                    state="complete",
                    expanded=False,
                )
            except BaseException:
                s6.update(label="⚠️ Confidence scoring failed (non-critical)", state="error")

    # ── PDF export ────────────────────────────────────────────────────────────
    if not error_msg:
        with st.status("📄 Exporting PDF...", expanded=True) as s7:
            st.write("Generating your marketing strategy PDF report...")
            try:
                export_strategy_pdf(full_input)
                s7.update(label="📄 PDF ready for download", state="complete", expanded=False)
            except BaseException:
                s7.update(label="⚠️ PDF export failed (non-critical)", state="error")

    # ── Results display ───────────────────────────────────────────────────────
    st.divider()

    if not error_msg:
        label = _score_label(int(overall_score))
        st.success(
            f"✅ Strategy generated successfully!  "
            f"Overall confidence: **{overall_score:.0f}/100 — {label}**"
        )
        st.balloons()
    else:
        st.error(error_msg)
        st.warning("Pipeline stopped. Partial results are shown below.")

    _render_tabs(results)


# ── Historical results view ───────────────────────────────────────────────────

elif any(
    _load(f)
    for f in [
        "research_result.txt", "analyst_result.txt",
        "audience_result.txt", "content_result.txt", "strategy_result.txt",
    ]
):
    st.info(
        "💡 **Previous results loaded.** Fill in the sidebar and click "
        "**🚀 Generate Strategy** to run a fresh analysis, "
        "or review the existing outputs below."
    )
    _render_tabs({})


# ── Empty state ───────────────────────────────────────────────────────────────

else:
    # Three metric cards
    c1, c2, c3 = st.columns(3)
    c1.metric("5 AI Agents", "Researcher → Strategist", "Fully automated pipeline")
    c2.metric("Local AI — No APIs", "phi3:latest via Ollama", "Runs entirely on your machine")
    c3.metric("Full PDF Report", "Auto-generated", "Download after every run")

    st.divider()
    st.markdown("### 👈 Get started — enter your business idea in the sidebar")
    st.divider()

    # Agent overview cards
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 🔍 Researcher")
        st.markdown(
            "Searches the live web for competitors, market trends, "
            "size estimates, and recent news using DuckDuckGo."
        )
    with col2:
        st.markdown("#### 📊 Analyst")
        st.markdown(
            "Runs a SWOT analysis and identifies market gaps "
            "and competitor weaknesses from the research."
        )
    with col3:
        st.markdown("#### 👥 Audience")
        st.markdown(
            "Builds two detailed buyer personas with goals, "
            "pain points, preferred channels, and buying triggers."
        )

    st.write("")
    col4, col5, col6 = st.columns(3)
    with col4:
        st.markdown("#### ✍️ Content")
        st.markdown(
            "Writes slogans, social media ads, scroll-stopping hooks, "
            "and email subject lines tailored to the personas."
        )
    with col5:
        st.markdown("#### 🧠 Strategist")
        st.markdown(
            "Synthesises everything into a complete strategy "
            "with KPIs, channel plan, and a 90-day action plan."
        )
    with col6:
        st.markdown("#### 📄 PDF Export")
        st.markdown(
            "Generates a professional PDF report with all findings, "
            "confidence scores, and extracted entities."
        )
