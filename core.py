"""CSV Doctor core logic: prep, detection, cleaning, algorithm suggestions."""
import io
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

NA_TOKENS = {"", "na", "n/a", "nan", "null", "none", "?", "-", "--", "missing"}
TASKS = ["Auto", "Classification", "Regression", "Time series forecasting",
         "NLP classification", "NLP regression", "Clustering / Anomaly detection"]


# ---------------------------------------------------------------- loading
def read_any(raw: bytes) -> pd.DataFrame:
    last = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


def basic_prep(df: pd.DataFrame, rename: bool = True) -> pd.DataFrame:
    """Non-optional typing fixes: strip spaces, NA tokens, numeric-looking text -> numbers."""
    df = df.copy()
    if rename:
        df.columns = [re.sub(r"\W+", "_", str(c).strip().lower()).strip("_") or f"col_{i}"
                      for i, c in enumerate(df.columns)]
    for c in df.select_dtypes(include="object").columns:
        s = df[c].astype("string").str.strip()
        s = s.mask(s.str.lower().isin(NA_TOKENS))
        num = pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")
        if s.notna().sum() and num.notna().sum() / s.notna().sum() > 0.95:
            df[c] = num.astype("float64")
        else:
            df[c] = s.astype(object).where(s.notna(), np.nan)
    return df


# -------------------------------------------------------------- detection
def detect_datetime(df):
    cols = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            cols.append(c)
        elif s.dtype == object:
            sample = s.dropna().astype(str).head(200)
            if len(sample) and sample.str.len().median() <= 30:
                if pd.to_datetime(sample, errors="coerce").notna().mean() > 0.9:
                    cols.append(c)
    return cols


def detect_text(df, dt_cols):
    out = []
    for c in df.select_dtypes(include="object").columns:
        if c in dt_cols:
            continue
        s = df[c].dropna().astype(str)
        if len(s) and s.str.split().str.len().mean() >= 6 and s.nunique() / len(s) > 0.5:
            out.append(c)
    return out


def is_classification_target(t: pd.Series) -> bool:
    return (not pd.api.types.is_numeric_dtype(t)) or t.nunique() <= 15


def infer_task(df, target, dt_cols, text_cols):
    if target is None:
        return "Clustering / Anomaly detection"
    cls = is_classification_target(df[target])
    if text_cols:
        return "NLP classification" if cls else "NLP regression"
    if dt_cols and not cls:
        return "Time series forecasting"
    return "Classification" if cls else "Regression"


# --------------------------------------------------------------- cleaning
def clean_text(s: str) -> str:
    s = re.sub(r"http\S+|www\.\S+|<[^>]+>", " ", s.lower())
    s = re.sub(r"[^a-z0-9\u0900-\u097f\s]", " ", s)  # keeps Devanagari
    return re.sub(r"\s+", " ", s).strip()


def clean(df, o, target, dt_cols, text_cols, task):
    df = df.copy()
    log = []
    ts = task == "Time series forecasting"
    shape0 = df.shape

    df = df.dropna(how="all").dropna(axis=1, how="all")
    keep = lambda cols: [c for c in cols if c in df.columns]  # noqa: E731
    dt_cols, text_cols = keep(dt_cols), keep(text_cols)
    if target not in df.columns:
        target = None

    if o["dedup"]:
        k = len(df)
        df = df.drop_duplicates()
        if k != len(df):
            log.append(f"Duplicate rows hataye: {k - len(df)}")

    drop = [c for c in df.columns if c != target and df[c].isna().mean() * 100 > o["miss_thresh"]]
    if drop:
        df = df.drop(columns=drop)
        log.append(f"> {o['miss_thresh']}% missing wale columns hataye: {drop}")

    if o["drop_const"]:
        const = [c for c in df.columns if c != target and df[c].nunique(dropna=True) <= 1]
        idl = [c for c in df.columns if c != target and c not in dt_cols
               and re.search(r"(^|_)(id|index)$|^unnamed", str(c).lower())
               and df[c].nunique() == len(df)]
        if const + idl:
            df = df.drop(columns=const + idl)
            log.append(f"Constant/ID-like columns hataye: {const + idl}")
    dt_cols, text_cols = keep(dt_cols), keep(text_cols)

    # ---- dates
    for c in dt_cols:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    if ts and dt_cols:
        d, k = dt_cols[0], len(df)
        df = df.dropna(subset=[d]).sort_values(d).drop_duplicates(subset=[d], keep="last").reset_index(drop=True)
        log.append(f"Date '{d}' pe sort kiya; invalid/duplicate timestamps hataye: {k - len(df)}")
        try:
            log.append(f"Inferred frequency: {pd.infer_freq(df[d]) or 'irregular / gaps hain'}")
        except Exception:  # noqa: BLE001
            pass
    elif o["date_parts"] and dt_cols:
        for c in dt_cols:
            for part in ("year", "month", "day", "dayofweek"):
                df[f"{c}_{part}"] = getattr(df[c].dt, part)
        df = df.drop(columns=dt_cols)
        log.append(f"Date columns se year/month/day/dayofweek nikale: {dt_cols}")
        dt_cols = []

    # ---- target
    if target:
        if ts and pd.api.types.is_numeric_dtype(df[target]):
            df[target] = df[target].interpolate(limit_direction="both")
        else:
            k = len(df)
            df = df.dropna(subset=[target])
            if k != len(df):
                log.append(f"Target missing wali rows hatayi: {k - len(df)}")

    # ---- imputation
    num = [c for c in df.select_dtypes("number").columns if c != target]
    cat = [c for c in df.columns if c not in num and c != target
           and c not in dt_cols and c not in text_cols]
    if num and df[num].isna().any().any():
        n = int(df[num].isna().sum().sum())
        if ts:
            df[num] = df[num].interpolate(limit_direction="both")
        df[num] = df[num].fillna(df[num].median() if o["num_impute"] == "median" else df[num].mean())
        log.append(f"Numeric missing ({n} cells) fill kiye: {'interpolation' if ts else o['num_impute']}")
    for c in cat:
        if df[c].isna().any():
            m = df[c].mode()
            df[c] = df[c].fillna(m.iloc[0] if o["cat_impute"] == "mode" and len(m) else "Unknown")
    if cat:
        log.append(f"Categorical missing fill kiye ({o['cat_impute']})")

    # ---- outliers
    if o["outliers"] != "None":
        mode_drop = o["outliers"].startswith("Drop") and not ts
        mask, tot = pd.Series(False, index=df.index), 0
        for c in num:
            if df[c].nunique() <= 2:
                continue
            q1, q3 = df[c].quantile([.25, .75])
            iqr = q3 - q1
            if iqr == 0:
                continue
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            out = (df[c] < lo) | (df[c] > hi)
            tot += int(out.sum())
            if mode_drop:
                mask |= out
            else:
                df[c] = df[c].clip(lo, hi)
        if mode_drop:
            df = df[~mask]
        log.append(f"Outliers (IQR) {'rows drop' if mode_drop else 'clip'} kiye: {tot} values flagged")

    # ---- text
    for c in text_cols:
        df[c] = df[c].fillna("").astype(str)
        if o["clean_text"]:
            df[c] = df[c].map(clean_text)
        k = len(df)
        df = df[df[c].str.len() > 0]
        log.append(f"Text column '{c}' clean kiya; empty rows hataye: {k - len(df)}")

    # ---- encoding
    cat_now = [c for c in df.columns if c not in text_cols and c != target and c not in dt_cols
               and not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])]
    if o["encode"] != "None" and cat_now:
        if o["encode"].startswith("Label"):
            for c in cat_now:
                df[c] = df[c].astype("category").cat.codes
        else:
            low = [c for c in cat_now if df[c].nunique() <= 15]
            for c in set(cat_now) - set(low):
                df[c] = df[c].astype("category").cat.codes
            df = pd.get_dummies(df, columns=low, dtype=int, drop_first=True)
        log.append(f"Categorical encode kiye ({o['encode']}): {cat_now}")

    # ---- scaling
    if o["scale"] != "None":
        cols = [c for c in df.select_dtypes("number").columns if c != target and df[c].nunique() > 2]
        if cols:
            if o["scale"].startswith("Standard"):
                df[cols] = (df[cols] - df[cols].mean()) / df[cols].std(ddof=0).replace(0, 1)
            else:
                rng = (df[cols].max() - df[cols].min()).replace(0, 1)
                df[cols] = (df[cols] - df[cols].min()) / rng
            log.append(f"Scaling ({o['scale']}) lagayi {len(cols)} columns pe")

    df = df.reset_index(drop=True)
    log.append(f"Shape: {shape0} → {df.shape}")
    return df, log


# ------------------------------------------------------------ suggestions
def profile_notes(df, target, task):
    notes, n = [], len(df)
    feats = [c for c in df.select_dtypes("number").columns if c != target]
    if n < 500:
        notes.append(f"Sirf {n} rows — data kam hai; simple/regularized models + cross-validation use karo.")
    if len(df.columns) > n:
        notes.append("Columns rows se zyada hain — feature selection / PCA / regularization zaroori.")
    if feats:
        sk = df[feats].skew().abs()
        if (sk > 1).any():
            notes.append(f"{int((sk > 1).sum())} columns skewed hain — log/Yeo-Johnson transform try karo (linear/NN models ke liye).")
        if len(feats) > 1:
            c = df[feats].corr().abs().where(lambda x: np.triu(np.ones(x.shape), 1).astype(bool)).stack()
            hi = c[c > 0.9]
            if len(hi):
                notes.append(f"{len(hi)} feature pairs me corr > 0.9 (e.g. {hi.idxmax()}) — ek drop karo (linear models ke liye).")
        if target and pd.api.types.is_numeric_dtype(df[target]) and task in ("Regression", "Time series forecasting"):
            ct = df[feats].corrwith(df[target]).abs()
            leak = ct[ct > 0.95].index.tolist()
            if leak:
                notes.append(f"Leakage ka shak: {leak} target se almost perfectly correlated hain.")
    if task == "Classification":
        vc = df[target].value_counts(normalize=True)
        if vc.min() < 0.2:
            notes.append(f"Class imbalance: minority class {vc.min():.1%} — class_weight / SMOTE use karo, accuracy pe depend mat karo.")
    return notes


def suggest(df, task, target, text_cols):
    n, R = len(df), []
    metrics = cv = ""
    if task == "Classification":
        imb = df[target].value_counts(normalize=True).min() < 0.2
        R = [("Baseline", "Logistic Regression, Decision Tree, KNN", "Fast & interpretable — pehle benchmark banao."),
             ("Best bet", "LightGBM, XGBoost, CatBoost, Random Forest", "Tabular data pe usually top; non-linear patterns pakadte hain.")]
        if n < 2000:
            R.append(("Small data", "SVM (RBF), Naive Bayes, Regularized Logistic", "Kam rows me overfitting kam."))
        if n >= 50000:
            R.append(("Deep learning", "MLP, TabNet, FT-Transformer", "Rows kaafi hain — par GBM se compare zaroor karo."))
        metrics = "F1-macro, PR-AUC, ROC-AUC" if imb else "Accuracy, F1, ROC-AUC"
        cv = "StratifiedKFold (5-fold)"
    elif task == "Regression":
        R = [("Baseline", "Linear / Ridge / Lasso / ElasticNet", "Interpretable benchmark."),
             ("Best bet", "LightGBM, XGBoost, Random Forest, GradientBoosting", "Non-linear tabular data me strong.")]
        if n < 2000:
            R.append(("Small data", "SVR, KNN Regressor, Gaussian Process", "Kam data pe smooth models."))
        if n >= 50000:
            R.append(("Deep learning", "MLP, TabNet", "Bade data pe try karo."))
        metrics = "RMSE, MAE, R²"
        cv = "KFold (5-fold)"
    elif task == "Time series forecasting":
        R = [("Baseline", "Naive / Seasonal Naive, Moving Average", "Koi bhi model isse behtar hona chahiye."),
             ("Statistical", "ETS (Holt-Winters), ARIMA/SARIMA, Prophet", "Chhote/univariate series pe strong, seasonality handle karte hain."),
             ("ML (best bet)", "LightGBM / XGBoost + lag, rolling & calendar features", "Extra columns (exogenous) ho to aksar sabse accha.")]
        if n >= 3000:
            R.append(("Deep learning", "LSTM/GRU, N-BEATS / N-HiTS, Temporal Fusion Transformer, PatchTST", "Lambi ya multiple series pe."))
        metrics = "MAE, RMSE, sMAPE, MASE"
        cv = "TimeSeriesSplit / rolling-origin — shuffle KABHI nahi"
    elif task in ("NLP classification", "NLP regression"):
        lin = "Logistic Regression / LinearSVC / Naive Bayes" if task == "NLP classification" else "Ridge / SVR"
        R = [("Baseline", f"TF-IDF + {lin}", "Text me strong aur fast baseline."),
             ("Embeddings", "sentence-transformers embeddings + LogReg / LightGBM", "Bina fine-tune ke semantic meaning milta hai.")]
        if n >= 2000:
            R.append(("Deep learning (best bet)", "Fine-tune DistilBERT / BERT / RoBERTa; Hindi-Hinglish ho to XLM-R / MuRIL", "Enough labelled data hai."))
        else:
            R.append(("Low data", "Zero/few-shot LLM ya SetFit", "Rows kam hain, full fine-tune risky."))
        metrics = "F1-macro" if task == "NLP classification" else "RMSE, MAE"
        cv = "StratifiedKFold" if task == "NLP classification" else "KFold"
    else:
        R = [("Clustering", "KMeans, Gaussian Mixture, Agglomerative, DBSCAN / HDBSCAN", "Arbitrary shapes/noise ke liye DBSCAN/HDBSCAN."),
             ("Dimensionality", "PCA, t-SNE, UMAP", "Visualise & noise kam karne ke liye."),
             ("Anomaly", "Isolation Forest, LOF, One-Class SVM, Autoencoder (DL)", "Rare/odd rows pakadne ke liye.")]
        if text_cols:
            R.append(("Text", "TF-IDF + KMeans, BERTopic / LDA", "Text clusters / topics."))
        metrics = "Silhouette, Davies-Bouldin"
        cv = "Labels nahi hain — stability aur domain check"
    return R, metrics, cv