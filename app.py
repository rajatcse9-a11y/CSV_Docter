import pandas as pd
import plotly.express as px
import streamlit as st

import core

st.set_page_config(page_title="CSV Doctor", page_icon="🩺", layout="wide")
st.title("🩺 CSV Doctor")
st.caption("CSV upload karo → EDA → clean CSV download → algorithm suggestions")

# ------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Cleaning options")
    o = {
        "rename": st.checkbox("Column names → snake_case", True),
        "dedup": st.checkbox("Duplicate rows hatao", True),
        "drop_const": st.checkbox("Constant / ID-like columns hatao", True),
        "miss_thresh": st.slider("Is % se zyada missing wale columns hatao", 10, 100, 60),
        "num_impute": st.selectbox("Numeric missing fill", ["median", "mean"]),
        "cat_impute": st.selectbox("Categorical missing fill", ["mode", "Unknown"]),
        "outliers": st.selectbox("Outliers (IQR)", ["None", "Clip (winsorize)", "Drop rows"]),
        "date_parts": st.checkbox("Date → year/month/day features (non time-series)", True),
        "clean_text": st.checkbox("Text columns clean karo", True),
        "encode": st.selectbox("Categorical encoding", ["None", "Label", "One-hot (≤15 unique) + Label"]),
        "scale": st.selectbox("Scaling", ["None", "Standard (z-score)", "MinMax"]),
    }
    st.caption("⚠️ Scaling/imputation ideally train-test split ke BAAD, train pe fit karke lagana chahiye "
               "(data leakage se bachne ke liye).")


@st.cache_data(show_spinner=False)
def load(raw: bytes, rename: bool) -> pd.DataFrame:
    return core.basic_prep(core.read_any(raw), rename)


file = st.file_uploader("CSV file upload karo", type=["csv", "txt"])
if not file:
    st.info("👆 Koi bhi CSV do — tabular, time series ya text. Baaki kaam yahi karega.")
    st.stop()

df0 = load(file.getvalue(), o["rename"])

# ------------------------------------------------------------ column setup
c1, c2, c3, c4 = st.columns(4)
tsel = c1.selectbox("Target column (optional)", ["(None)"] + list(df0.columns))
target = None if tsel == "(None)" else tsel
feat_cols = [c for c in df0.columns if c != target]
dt_cols = c2.multiselect("Date/time columns", feat_cols, default=core.detect_datetime(df0[feat_cols]))
text_cols = c3.multiselect("Text columns", [c for c in feat_cols if c not in dt_cols],
                           default=core.detect_text(df0[feat_cols], dt_cols))
task_sel = c4.selectbox("Problem type", core.TASKS)
task = core.infer_task(df0, target, dt_cols, text_cols) if task_sel == "Auto" else task_sel
if task != "Clustering / Anomaly detection" and target is None:
    st.warning("Is problem type ke liye target column select karo.")
    st.stop()

tab_eda, tab_clean, tab_algo = st.tabs(["📊 EDA", "🧹 Clean & Download", "🤖 Algorithm Suggestions"])

# ------------------------------------------------------------ EDA
with tab_eda:
    m = st.columns(5)
    m[0].metric("Rows", f"{len(df0):,}")
    m[1].metric("Columns", df0.shape[1])
    m[2].metric("Duplicates", int(df0.duplicated().sum()))
    m[3].metric("Missing cells %", f"{df0.isna().mean().mean() * 100:.1f}")
    m[4].metric("Detected task", task)

    st.subheader("Column summary")
    summ = pd.DataFrame({
        "dtype": df0.dtypes.astype(str),
        "missing_%": (df0.isna().mean() * 100).round(2),
        "unique": df0.nunique(),
        "example": df0.apply(lambda s: str(s.dropna().iloc[0])[:40] if s.notna().any() else ""),
    })
    st.dataframe(summ, use_container_width=True)

    miss = summ[summ["missing_%"] > 0].reset_index().rename(columns={"index": "column"})
    if len(miss):
        st.plotly_chart(px.bar(miss, x="column", y="missing_%", title="Missing values %"), use_container_width=True)

    num_cols = df0.select_dtypes("number").columns.tolist()
    if num_cols:
        st.subheader("Numeric summary")
        d = df0[num_cols].describe().T
        d["skew"] = df0[num_cols].skew()
        st.dataframe(d.round(3), use_container_width=True)

    st.subheader("Column explorer")
    col = st.selectbox("Column chuno", df0.columns, key="explore")
    if pd.api.types.is_numeric_dtype(df0[col]):
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(df0, x=col, title=f"{col} distribution"), use_container_width=True)
        b.plotly_chart(px.box(df0, y=col, title=f"{col} outliers"), use_container_width=True)
    else:
        vc = df0[col].astype(str).value_counts().head(20).reset_index()
        vc.columns = [col, "count"]
        st.plotly_chart(px.bar(vc, x=col, y="count", title=f"{col} top values"), use_container_width=True)

    if len(num_cols) > 1:
        st.subheader("Correlation")
        corr = df0[num_cols[:30]].corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                                  color_continuous_scale="RdBu_r"), use_container_width=True)

    if target:
        st.subheader(f"Target: {target}")
        if core.is_classification_target(df0[target]):
            vc = df0[target].astype(str).value_counts().reset_index()
            vc.columns = [target, "count"]
            st.plotly_chart(px.bar(vc, x=target, y="count", title="Class balance"), use_container_width=True)
        else:
            st.plotly_chart(px.histogram(df0, x=target, title="Target distribution"), use_container_width=True)

    if dt_cols and num_cols:
        st.subheader("Time plot")
        y = st.selectbox("Numeric column", num_cols, key="tsy")
        t = df0[[dt_cols[0], y]].copy()
        t[dt_cols[0]] = pd.to_datetime(t[dt_cols[0]], errors="coerce")
        st.plotly_chart(px.line(t.dropna().sort_values(dt_cols[0]), x=dt_cols[0], y=y), use_container_width=True)

    for tc in text_cols:
        wc = df0[tc].fillna("").astype(str).str.split().str.len()
        st.plotly_chart(px.histogram(wc, title=f"'{tc}' word count"), use_container_width=True)

# ------------------------------------------------------------ Clean
df_clean, log = core.clean(df0, o, target, dt_cols, text_cols, task)

with tab_clean:
    st.subheader("Cleaning report")
    for line in log:
        st.write("•", line)
    a, b = st.columns(2)
    a.metric("Before", f"{df0.shape[0]:,} × {df0.shape[1]}")
    b.metric("After", f"{df_clean.shape[0]:,} × {df_clean.shape[1]}")
    st.dataframe(df_clean.head(100), use_container_width=True)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Clean CSV", df_clean.to_csv(index=False).encode("utf-8"),
                       "cleaned.csv", "text/csv", type="primary")
    d2.download_button("⬇️ Cleaning report (.txt)", "\n".join(log).encode("utf-8"), "cleaning_report.txt")

# ------------------------------------------------------------ Algorithms
with tab_algo:
    st.subheader(f"Detected problem: {task}")
    for n in core.profile_notes(df_clean, target if target in df_clean else None, task):
        st.warning(n)
    recs, metrics, cv = core.suggest(df_clean, task, target, text_cols)
    for tier, models, why in recs:
        with st.container(border=True):
            st.markdown(f"**{tier}** → {models}")
            st.caption(why)
    st.info(f"**Metrics:** {metrics}\n\n**Validation:** {cv}")
    st.caption("Tip: baseline → best bet → (zarurat ho to) deep learning. Hamesha cross-validation se compare karo.")