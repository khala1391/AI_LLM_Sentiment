"""Customer Feedback Analytics — Streamlit Dashboard"""
from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ── HuggingFace token (suppresses unauthenticated-request warning) ─
_hf_token = st.secrets.get("HF_TOKEN", os.getenv("HF_TOKEN", ""))
if _hf_token:
    os.environ["HF_TOKEN"] = _hf_token

from src.aggregate import compute_kpis
from src.preprocess import clean_text
from src.sentiment import SentimentAnalyzer
from src.topic_model import TopicModeler

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Feedback Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ──────────────────────────────────────────────────────────
st.markdown(
    """
<style>
  .block-container {
    padding-top: 3.5rem !important;
    padding-bottom: 0.25rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    max-width: 100% !important;
  }
  [data-testid="stMetric"] {
    background: #f8f9fa;
    border-radius: 8px;
    padding: 0.45rem 0.6rem !important;
    border-left: 3px solid #4a7fc1;
  }
  [data-testid="stMetricValue"] { font-size: 1.35rem !important; }
  [data-testid="stMetricLabel"] { font-size: 0.70rem !important; }
  [data-testid="stMetricDelta"]  { font-size: 0.70rem !important; }
  hr { margin: 0.2rem 0 !important; }

  /* Profile badge — fixed top-right, BELOW Streamlit toolbar icons */
  #profile-badge {
    position: fixed;
    top: 3.5rem;
    right: 1rem;
    z-index: 2147483647;
    display: flex; align-items: center; gap: 0.45rem;
    pointer-events: auto;
  }
  #profile-badge img {
    width: 38px; height: 38px; border-radius: 50%;
    object-fit: cover; border: 2px solid #4a7fc1; flex-shrink: 0;
  }
  #profile-badge a.li-btn {
    display: inline-flex; align-items: center; gap: 0.35rem;
    background: #3b6fc4; color: white !important; text-decoration: none;
    padding: 0.28rem 0.75rem; border-radius: 8px; font-size: 0.82rem;
    font-weight: 600; line-height: 1; font-family: sans-serif;
  }
  #profile-badge a.li-btn:hover { background: #2d57a8; }
  [data-testid="stFileUploaderDropzone"] { padding: 0.6rem 1rem !important; }
  .stDataFrame { font-size: 0.78rem !important; }
</style>
""",
    unsafe_allow_html=True,
)

# ── Profile badge ─────────────────────────────────────────────────
_profile_b64 = ""
for _p in [ROOT / "assets" / "profile.png", ROOT / "profile.jpg", ROOT / "profile.png"]:
    if _p.exists():
        with open(_p, "rb") as _f:
            _profile_b64 = base64.b64encode(_f.read()).decode()
        break

_li_svg = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" '
    'fill="white" viewBox="0 0 24 24" style="flex-shrink:0">'
    '<path d="M19 0h-14c-2.761 0-5 2.239-5 5v14c0 2.761 2.239 5 5 5h14'
    "c2.762 0 5-2.239 5-5v-14c0-2.761-2.238-5-5-5zm-11 19h-3v-11h3v11z"
    "m-1.5-12.268c-.966 0-1.75-.79-1.75-1.764s.784-1.764 1.75-1.764"
    " 1.75.79 1.75 1.764-.783 1.764-1.75 1.764zm13.5 12.268h-3v-5.604"
    "c0-3.368-4-3.113-4 0v5.604h-3v-11h3v1.765c1.396-2.586 7-2.777"
    ' 7 2.476v6.759z"/></svg>'
)
_img_html = (
    f'<img src="data:image/jpeg;base64,{_profile_b64}" alt="profile" />'
    if _profile_b64 else ""
)
st.markdown(
    f"""<div id="profile-badge">
  {_img_html}
  <a class="li-btn" href="https://www.linkedin.com/in/yuttapong-m/" target="_blank">
    {_li_svg} yuttapong-m
  </a>
</div>""",
    unsafe_allow_html=True,
)

# ── Constants ─────────────────────────────────────────────────────
REQUIRED_COLS = ["review_id", "text", "date"]
SAMPLE_PATH = ROOT / "data" / "raw" / "reviews_th.csv"
TEMPLATE_PATH = ROOT / "data" / "raw" / "template.csv"
SAMPLE_RESULTS_PATH = ROOT / "data" / "processed" / "sample_results.csv"
CHART_H = 240


# ── Session state init ────────────────────────────────────────────
# result_source: "preview" = pre-computed sample | "custom" = user upload
if "result_df" not in st.session_state:
    st.session_state.result_df = None
    st.session_state.result_source = None

# Auto-load pre-computed sample on first visit
if st.session_state.result_df is None and SAMPLE_RESULTS_PATH.exists():
    _pre = pd.read_csv(SAMPLE_RESULTS_PATH)
    _pre["date"] = pd.to_datetime(_pre["date"])
    st.session_state.result_df = _pre
    st.session_state.result_source = "preview"


# ── Helpers ───────────────────────────────────────────────────────
def _load_preview() -> None:
    """Reset dashboard to pre-computed sample results."""
    if SAMPLE_RESULTS_PATH.exists():
        df = pd.read_csv(SAMPLE_RESULTS_PATH)
        df["date"] = pd.to_datetime(df["date"])
        st.session_state.result_df = df
        st.session_state.result_source = "preview"
    else:
        st.session_state.result_df = None
        st.session_state.result_source = None


def validate(df: pd.DataFrame) -> list[tuple[str, bool, str]]:
    return [
        (
            "คอลัมน์ที่จำเป็นครบ (review_id, text, date)",
            all(c in df.columns for c in REQUIRED_COLS),
            f"เพิ่มคอลัมน์ที่หายไป: {', '.join(c for c in REQUIRED_COLS if c not in df.columns)}",
        ),
        (
            "คอลัมน์ text มีข้อมูล",
            "text" in df.columns and df["text"].notna().sum() > 0,
            "คอลัมน์ text ต้องมีข้อมูลอย่างน้อย 1 แถวที่ไม่ว่าง",
        ),
        (
            "review_id ไม่ซ้ำกัน",
            "review_id" in df.columns and df["review_id"].nunique() == len(df),
            "มี review_id ซ้ำกัน — ทำให้แต่ละแถวมี ID ไม่ซ้ำ",
        ),
        (
            "คอลัมน์ date แปลงเป็นวันที่ได้",
            "date" in df.columns and pd.to_datetime(df["date"], errors="coerce").notna().all(),
            "ตรวจสอบรูปแบบวันที่ เช่น YYYY-MM-DD",
        ),
        (
            f"จำนวนแถว ≥ 5 (มี {len(df)} แถว)",
            len(df) >= 5,
            "ต้องมีข้อมูลอย่างน้อย 5 แถว",
        ),
    ]


@st.cache_resource(show_spinner=False)
def _sentiment_analyzer() -> SentimentAnalyzer:
    return SentimentAnalyzer(mode="lexicon")


@st.cache_resource(show_spinner=False)
def _topic_modeler() -> TopicModeler:
    return TopicModeler(save_path=str(ROOT / "models" / "bertopic_model"))


@st.cache_data(show_spinner=False, ttl=3600)
def _run_pipeline(df_json: str) -> str:
    df = pd.read_json(io.StringIO(df_json))
    df["clean_text"] = df["text"].apply(clean_text)
    df["date"] = pd.to_datetime(df["date"])
    analyzer = _sentiment_analyzer()
    results = analyzer.analyze_batch(df["clean_text"].tolist())
    df["sentiment_label"] = [r[0] for r in results]
    df["sentiment_score"] = [r[1] for r in results]
    modeler = _topic_modeler()
    ids, labels, kws = modeler.fit_transform(df["clean_text"].tolist())
    df["topic_id"] = ids
    df["topic_label"] = labels
    df["topic_keywords"] = kws
    return df.to_json(date_format="iso")


# ── Header ────────────────────────────────────────────────────────
st.markdown("## 📊 Customer Feedback Analytics")
st.divider()

# ── Upload zone ───────────────────────────────────────────────────
col_up, col_tmpl, col_smpl = st.columns([3, 1.3, 1.2])

with col_up:
    uploaded_file = st.file_uploader(
        "อัปโหลดไฟล์รีวิว",
        type=["csv", "xlsx"],
        label_visibility="collapsed",
        help=(
            "รองรับ .csv และ .xlsx  |  ขนาดไม่เกิน 50 MB\n\n"
            "**คอลัมน์ที่จำเป็น:** review_id, text, date\n\n"
            "**คอลัมน์เสริม:** rating, product_id, source"
        ),
    )

with col_tmpl:
    _tmpl_bytes = TEMPLATE_PATH.read_bytes() if TEMPLATE_PATH.exists() else b""
    st.download_button(
        "⬇ Template",
        data=_tmpl_bytes,
        file_name="template.csv",
        mime="text/csv",
        use_container_width=True,
        help="ดาวน์โหลด CSV template 5 แถวพร้อมตัวอย่างข้อมูลภาษาไทย",
    )

with col_smpl:
    # "Sample" button — resets to pre-computed preview (clears custom data)
    btn_label = "🔄 Reset Sample" if st.session_state.result_source == "custom" else "▶ Sample Data"
    if st.button(
        btn_label,
        use_container_width=True,
        help="โหลดผลตัวอย่าง pre-computed 200 รีวิว (ไม่ต้องรอ model รัน)\nกด Reset เพื่อล้างข้อมูลที่อัปโหลดและกลับมาที่ sample",
    ):
        _load_preview()
        st.rerun()

# ── Handle file upload → validate → run pipeline ─────────────────
if uploaded_file is not None:
    df_raw = (
        pd.read_excel(uploaded_file)
        if uploaded_file.name.endswith(".xlsx")
        else pd.read_csv(uploaded_file)
    )
    checks = validate(df_raw)
    all_valid = all(ok for _, ok, _ in checks)

    if all_valid:
        st.success(f"✅ ไฟล์ถูกต้อง — {uploaded_file.name} ({len(df_raw):,} รีวิว)")
        if st.button("▶ วิเคราะห์ข้อมูล", type="primary",
                     help="รันทั้ง sentiment analysis และ topic modeling บนข้อมูลที่อัปโหลด"):
            with st.spinner("กำลังวิเคราะห์… (ครั้งแรกอาจใช้เวลาสักครู่)"):
                result_json = _run_pipeline(df_raw.to_json())
            df_new = pd.read_json(io.StringIO(result_json))
            df_new["date"] = pd.to_datetime(df_new["date"])
            st.session_state.result_df = df_new
            st.session_state.result_source = "custom"
            st.rerun()
    else:
        with st.expander("❌ พบปัญหาในไฟล์ — คลิกเพื่อดูรายละเอียด", expanded=True):
            for name, ok, hint in checks:
                icon = "✅" if ok else "❌"
                st.markdown(f"{icon} **{name}**" + (f"  \n&nbsp;&nbsp;&nbsp;💡 {hint}" if not ok else ""))

# ── Dashboard ─────────────────────────────────────────────────────
if st.session_state.result_df is not None:
    df = st.session_state.result_df

    # Source banner
    if st.session_state.result_source == "preview":
        st.info(
            "📊 **ผลตัวอย่าง** (pre-computed จาก sample 200 รีวิวภาษาไทย) — "
            "อัปโหลดไฟล์ของคุณแล้วกด **วิเคราะห์ข้อมูล** เพื่อดูผลจริง",
            icon=None,
        )
    else:
        st.success("✅ **ผลการวิเคราะห์จากข้อมูลของคุณ**", icon=None)

    kpis = compute_kpis(df)

    # ── KPI row ──────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("รีวิวทั้งหมด", f"{kpis['total']:,}",
              help="จำนวนรีวิวที่ผ่านการตรวจสอบและนำเข้าระบบทั้งหมด")
    k2.metric("Positive %", f"{kpis['positive_pct']:.1f}%",
              delta=f"Negative {kpis['negative_pct']:.1f}%",
              help="เปอร์เซ็นต์รีวิว sentiment เชิงบวก | delta = สัดส่วน negative")
    k3.metric("Topic หลัก", kpis["top_topic"],
              help="หัวข้อที่ลูกค้าพูดถึงมากที่สุด")
    k4.metric("Rating เฉลี่ย",
              f"{kpis['avg_rating']:.2f} ★" if kpis["avg_rating"] else "N/A",
              help="ค่าเฉลี่ย rating 1–5 ดาว (แสดงเฉพาะเมื่อมีคอลัมน์ rating)")

    st.divider()

    # ── Charts row 1 ─────────────────────────────────────────────
    color_map = {"positive": "#2ecc71", "neutral": "#f39c12", "negative": "#e74c3c"}
    c1, c2 = st.columns([6, 4])

    with c1:
        topic_opts = ["ทุก Topic"] + sorted(df["topic_label"].unique().tolist())
        sel = st.selectbox(
            "กรอง trend", topic_opts, label_visibility="collapsed",
            help="เลือก topic เพื่อดู sentiment trend เฉพาะ topic นั้น",
        )
        df_t = df if sel == "ทุก Topic" else df[df["topic_label"] == sel]
        trend = (
            df_t.assign(month=df_t["date"].dt.to_period("M").astype(str))
            .groupby(["month", "sentiment_label"])
            .size().reset_index(name="count")
        )
        fig_trend = px.line(
            trend, x="month", y="count", color="sentiment_label",
            color_discrete_map=color_map,
            title="📈 Sentiment Trend รายเดือน",
            labels={"month": "", "count": "รีวิว", "sentiment_label": ""},
            height=CHART_H,
        )
        fig_trend.update_layout(margin=dict(t=32, b=15, l=0, r=5),
                                legend=dict(orientation="h", y=-0.15, x=0))
        st.plotly_chart(fig_trend, use_container_width=True, config={"displayModeBar": False})

    with c2:
        sc = df["sentiment_label"].value_counts().reset_index()
        sc.columns = ["sentiment", "count"]
        fig_donut = px.pie(
            sc, values="count", names="sentiment",
            color="sentiment", color_discrete_map=color_map,
            hole=0.5, title="🍩 Sentiment Overview", height=CHART_H,
        )
        fig_donut.update_layout(margin=dict(t=32, b=0, l=0, r=0),
                                legend=dict(orientation="h", y=-0.1, x=0.1))
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

    # ── Charts row 2 ─────────────────────────────────────────────
    c3, c4 = st.columns([5, 5])

    with c3:
        tc = df["topic_label"].value_counts().reset_index()
        tc.columns = ["topic", "count"]
        fig_bar = px.bar(
            tc.head(10), x="count", y="topic", orientation="h",
            title="📊 Topic Distribution (Top 10)",
            labels={"count": "รีวิว", "topic": ""},
            color="count", color_continuous_scale="Blues",
            height=CHART_H + 20,
        )
        fig_bar.update_layout(margin=dict(t=32, b=15, l=0, r=5),
                              coloraxis_showscale=False,
                              yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    with c4:
        hm = (
            df.groupby(["topic_label", "sentiment_label"])
            .size().unstack(fill_value=0)
            .reindex(columns=["positive", "neutral", "negative"], fill_value=0)
        )
        # ใช้ Purples — neutral sequential scale ไม่สื่อว่าค่าสูง = ดี
        # หลีกเลี่ยงการสับสนระหว่างสีเขียว (positive sentiment) กับ "ค่าสูงในคอลัมน์ negative"
        fig_heat = go.Figure(go.Heatmap(
            z=hm.values,
            x=hm.columns.tolist(),
            y=hm.index.tolist(),
            colorscale="Purples",
            text=hm.values,
            texttemplate="%{text}",
            showscale=False,
        ))
        fig_heat.update_layout(
            title="🔢 Topic × Sentiment (จำนวนรีวิว)",
            margin=dict(t=32, b=15, l=0, r=0),
            height=CHART_H + 20,
        )
        st.plotly_chart(fig_heat, use_container_width=True, config={"displayModeBar": False})

    st.divider()

    # ── Review table ─────────────────────────────────────────────
    tf1, tf2, tf3, tf4, tf5 = st.columns([2.2, 1.8, 1.4, 1.4, 1.2])

    with tf1:
        search = st.text_input("search", placeholder="🔍 ค้นหาในรีวิว...",
                               label_visibility="collapsed",
                               help="พิมพ์คำเพื่อกรองรีวิวที่มีข้อความนั้น")
    with tf2:
        ft_topic = st.selectbox("topic_filter",
                                ["ทุก Topic"] + sorted(df["topic_label"].unique().tolist()),
                                label_visibility="collapsed",
                                help="กรองรีวิวตาม topic")
    with tf3:
        ft_sent = st.selectbox("sent_filter",
                               ["ทั้งหมด", "positive", "neutral", "negative"],
                               label_visibility="collapsed",
                               help="กรองตาม sentiment label")
    with tf4:
        csv_out = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇ Download Results", data=csv_out,
            file_name="feedback_results.csv", mime="text/csv",
            use_container_width=True,
            help=(
                "ดาวน์โหลดผลลัพธ์ทั้งหมดพร้อมคอลัมน์ที่เพิ่ม:\n"
                "topic_id, topic_label, topic_keywords, sentiment_label, sentiment_score, clean_text"
            ),
        )
    with tf5:
        if st.button("🗑 Clear", use_container_width=True,
                     help="ล้างผลลัพธ์ปัจจุบันและกลับไปแสดงผลตัวอย่าง pre-computed"):
            _load_preview()
            st.rerun()

    # Apply filters
    df_view = df.copy()
    if search:
        df_view = df_view[df_view["text"].str.contains(search, case=False, na=False)]
    if ft_topic != "ทุก Topic":
        df_view = df_view[df_view["topic_label"] == ft_topic]
    if ft_sent != "ทั้งหมด":
        df_view = df_view[df_view["sentiment_label"] == ft_sent]

    show_cols = ["review_id", "text", "topic_label", "sentiment_label", "sentiment_score", "date"]
    st.dataframe(
        df_view[show_cols].head(200),
        use_container_width=True,
        height=260,
        column_config={
            "review_id":       st.column_config.TextColumn("ID", width="small"),
            "text":            st.column_config.TextColumn("รีวิว", width="large"),
            "topic_label":     st.column_config.TextColumn("Topic", width="medium"),
            "sentiment_label": st.column_config.TextColumn("Sentiment", width="small"),
            "sentiment_score": st.column_config.NumberColumn("Score", format="%.2f", width="small"),
            "date":            st.column_config.DateColumn("วันที่", width="small"),
        },
    )
    st.caption(
        f"แสดง {min(200, len(df_view)):,} จาก {len(df_view):,} รีวิว"
        + (f" (กรองจาก {kpis['total']:,})" if len(df_view) < kpis["total"] else "")
    )

else:
    st.info(
        "📤 **อัปโหลดไฟล์รีวิว** เพื่อเริ่มวิเคราะห์\n\n"
        "ใช้ **⬇ Template** เพื่อดาวน์โหลดตัวอย่างรูปแบบไฟล์"
    )
