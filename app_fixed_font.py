# app.py
# Streamlit online prediction app for the final best model
# Run locally:
#   streamlit run app.py

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent

MODEL_FILE = "best_model_bundle.joblib"
INFO_FILE = "best_model_info.json"
SUMMARY_FILE = "best_model_summary.csv"
README_FILE = "best_model_readme.txt"


st.set_page_config(
    page_title="Depression Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #15242b 0%, #20343c 100%);
}
[data-testid="stSidebar"] * {
    color: #ffffff;
}
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label,
[data-testid="stSidebar"] .stSelectbox label {
    font-weight: 700;
}
.main-title {
    font-size: 2.1rem;
    font-weight: 800;
    margin-bottom: 0.1rem;
}
.subtitle {
    color: #5d6770;
    margin-bottom: 1.2rem;
}
.block-card {
    border: 1px solid #e8edf2;
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    background: #ffffff;
    box-shadow: 0 2px 10px rgba(20, 40, 60, 0.04);
}
.risk-low {
    padding: 1rem;
    border-radius: 12px;
    background: #edf8f0;
    border: 1px solid #b8e3c2;
    color: #145c2e;
    font-weight: 700;
}
.risk-high {
    padding: 1rem;
    border-radius: 12px;
    background: #fff1f1;
    border: 1px solid #ffc7c7;
    color: #9b1c1c;
    font-weight: 700;
}
.small-note {
    color: #667085;
    font-size: 0.92rem;
}

/* Fix transparent/white text in input widgets.
   Sidebar labels stay white, but values inside white input boxes must be dark. */
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea,
[data-testid="stSidebar"] select,
[data-testid="stSidebar"] [data-baseweb="input"] input,
[data-testid="stSidebar"] [data-baseweb="select"] div,
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="textarea"] textarea {
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    background-color: #ffffff !important;
}

[data-testid="stSidebar"] .stNumberInput input,
[data-testid="stSidebar"] .stTextInput input {
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    background-color: #ffffff !important;
}

/* Slider numbers/tick marks should remain readable. */
[data-testid="stSidebar"] [data-testid="stTickBar"] *,
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {
    color: #ffffff !important;
}

/* Main dataframe/input text should also be dark. */
[data-testid="stDataFrame"] *,
[data-testid="stTable"] *,
div[data-testid="stMetricValue"] {
    color: #111827;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def stop_app(message: str) -> None:
    st.error(message)
    try:
        st.stop()
    except Exception:
        sys.exit(message)


def find_file(default_name: str, suffix: str) -> Optional[Path]:
    p = APP_DIR / default_name
    if p.exists():
        return p
    candidates = sorted(APP_DIR.glob(f"*{suffix}"))
    return candidates[0] if candidates else None


@st.cache_resource
def load_joblib(path: str) -> Any:
    return joblib.load(path)


@st.cache_data
def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def get_value(bundle: Any, info: Dict[str, Any], key: str, default: Any = None) -> Any:
    if isinstance(bundle, dict) and key in bundle:
        return bundle[key]
    if isinstance(info, dict) and key in info:
        return info[key]
    return default


def to_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    try:
        return [str(x) for x in list(value)]
    except Exception:
        return []


def unique(items: List[str]) -> List[str]:
    out, seen = [], set()
    for x in items:
        if x and x not in seen:
            out.append(x)
            seen.add(x)
    return out


def extract_model(bundle: Any) -> Any:
    if isinstance(bundle, dict):
        for key in ["best_model", "model", "pipeline", "estimator", "clf", "classifier"]:
            if key in bundle and bundle[key] is not None:
                return bundle[key]
        return None
    return bundle


def get_feature_sets(bundle: Any, info: Dict[str, Any], model: Any, scaler: Any) -> Tuple[List[str], List[str], List[str]]:
    """Return required input features, scaler features, and model features.

    Some training scripts fit the scaler on all variables, then fit the final model on selected variables.
    In that case, Streamlit must pass all scaler variables to scaler.transform(), then select only final
    model variables before calling predict_proba().
    """
    # =========================
    # 优先使用 LASSO 最终变量
    # =========================

    saved_features = []

    priority_keys = [
        "lasso_selected_features",
        "selected_features",
        "feature_names",
        "features",
        "input_features",
        "model_features"
    ]

    for key in priority_keys:
        vals = to_list(get_value(bundle, info, key, None))
        if vals:
            saved_features.extend(vals)

    saved_features = unique(saved_features)

    # 如果 JSON / bundle 中已经保存最终变量
    # 就完全使用它，不再读取 scaler.feature_names_in_
    if saved_features:
        required_features = saved_features
        scaler_features = saved_features
        model_features = saved_features

    else:
        # fallback（仅防止老模型报错）
        scaler_features = (
            to_list(getattr(scaler, "feature_names_in_", None))
            if scaler is not None else []
        )

        model_features = (
            to_list(getattr(model, "feature_names_in_", None))
            if model is not None else []
        )

        required_features = unique(model_features or scaler_features)

    return required_features, scaler_features, model_features


def default_for_feature(feature: str) -> float:
    name = feature.lower()
    if "sleep" in name:
        return 7.0
    if "cognition" in name:
        return 20.0
    if "chronic" in name or "count" in name:
        return 1.0
    if "life satisfaction" in name:
        return 3.0
    return 0.0


def help_for_feature(feature: str) -> str:
    tips = {
        "Gender": "通常按训练编码输入，例如 1=male，0=female；以论文/数据字典为准。",
        "Rural": "通常为二分类变量，例如 1=农村，0=城市；以训练编码为准。",
        "Partnered": "通常为二分类变量，例如 1=有配偶/伴侣，0=无；以训练编码为准。",
        "Sleep time at night": "夜间睡眠时长，单位通常为小时。",
        "Chronic Disease Count": "慢性病数量。",
        "Cognition Total": "认知总分。",
    }
    return tips.get(feature, "请输入与训练数据一致的数值编码。")


def build_input_df(values: Dict[str, float], features: List[str]) -> pd.DataFrame:
    return pd.DataFrame([{f: float(values.get(f, 0.0)) for f in features}])


def prepare_for_model(
    df: pd.DataFrame,
    required_features: List[str],
    scaler_features: List[str],
    model_features: List[str],
    scaler: Any,
) -> Any:
    missing = [c for c in required_features if c not in df.columns]
    if missing:
        raise ValueError("缺少以下变量：" + "、".join(missing))

    numeric = df[required_features].copy()
    for col in numeric.columns:
        numeric[col] = pd.to_numeric(numeric[col], errors="coerce")
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError("以下变量为空或无法转换为数字：" + "、".join(bad))

    if scaler is not None:
        X_scaler = numeric[scaler_features]
        scaled = scaler.transform(X_scaler)
        scaled_df = pd.DataFrame(scaled, columns=scaler_features, index=df.index)
        X_model = scaled_df[model_features] if model_features else scaled_df
    else:
        X_model = numeric[model_features] if model_features else numeric

    return X_model


def predict_df(
    df: pd.DataFrame,
    model: Any,
    scaler: Any,
    required_features: List[str],
    scaler_features: List[str],
    model_features: List[str],
    threshold: float,
) -> pd.DataFrame:
    X_model = prepare_for_model(df, required_features, scaler_features, model_features, scaler)

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X_model)[:, 1]
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X_model)
        prob = 1 / (1 + np.exp(-score))
    else:
        prob = np.asarray(model.predict(X_model), dtype=float)

    label = (prob >= threshold).astype(int)
    out = df.copy()
    out["Predicted_Probability"] = prob
    out["Predicted_Label"] = label
    out["Risk_Group"] = np.where(label == 1, "High risk / Positive", "Low risk / Negative")
    return out


def single_probability(values: Dict[str, float], model: Any, scaler: Any, required_features: List[str], scaler_features: List[str], model_features: List[str]) -> float:
    row = build_input_df(values, required_features)
    pred = predict_df(row, model, scaler, required_features, scaler_features, model_features, threshold=0.5)
    return float(pred.loc[0, "Predicted_Probability"])


def local_contributions(
    current: Dict[str, float],
    reference: Dict[str, float],
    model: Any,
    scaler: Any,
    required_features: List[str],
    scaler_features: List[str],
    model_features: List[str],
) -> pd.DataFrame:
    baseline = single_probability(reference, model, scaler, required_features, scaler_features, model_features)
    rows = []
    for f in required_features:
        tmp = dict(reference)
        tmp[f] = float(current.get(f, 0.0))
        p = single_probability(tmp, model, scaler, required_features, scaler_features, model_features)
        rows.append({
            "Feature": f,
            "Input_Value": float(current.get(f, 0.0)),
            "Reference_Value": float(reference.get(f, 0.0)),
            "Baseline_Probability": baseline,
            "Feature_Only_Probability": p,
            "Risk_Contribution": p - baseline,
            "Direction": "Increase risk" if p - baseline >= 0 else "Decrease risk",
        })
    df = pd.DataFrame(rows)
    return df.reindex(df["Risk_Contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def plot_waterfall(contrib: pd.DataFrame, baseline: float, final: float, top_n: int = 12):
    """Horizontal waterfall plot similar to common clinical risk calculators."""
    d = contrib.head(top_n).copy()
    if d.empty:
        return None

    # Add "other features" so the bars connect visually to the final probability.
    shown_sum = float(d["Risk_Contribution"].sum())
    other = final - baseline - shown_sum
    if abs(other) > 1e-6 and len(contrib) > top_n:
        d = pd.concat([
            d,
            pd.DataFrame([{
                "Feature": f"{len(contrib) - top_n} other features",
                "Risk_Contribution": other,
                "Input_Value": np.nan,
                "Reference_Value": np.nan,
                "Direction": "Increase risk" if other >= 0 else "Decrease risk",
            }])
        ], ignore_index=True)

    labels = d["Feature"].tolist()
    contribs = d["Risk_Contribution"].astype(float).tolist()

    cumulative = baseline
    y = np.arange(len(labels))
    starts, widths, colors = [], [], []
    for c in contribs:
        if c >= 0:
            starts.append(cumulative)
            widths.append(c)
            colors.append("#ffd43b")
        else:
            starts.append(cumulative + c)
            widths.append(abs(c))
            colors.append("#b03060")
        cumulative += c

    fig_h = max(5.2, 0.45 * len(labels) + 1.5)
    fig, ax = plt.subplots(figsize=(11, fig_h))

    ax.barh(y, widths, left=starts, height=0.62, color=colors, edgecolor="#555555", linewidth=0.8)

    for i, (s, w, c) in enumerate(zip(starts, widths, contribs)):
        ax.text(s + w / 2, i, f"{c:+.3f}", ha="center", va="center", fontsize=9, color="#222222")

    ax.axvline(baseline, color="#555555", linewidth=1.2, linestyle="--")
    ax.axvline(final, color="#222222", linewidth=1.4)
    ax.text(baseline, len(labels) - 0.35, f"E[f(x)]={baseline:.3f}", ha="center", va="bottom", fontsize=9)
    ax.text(final, -0.75, f"f(x)={final:.3f}", ha="center", va="top", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Prediction probability")
    ax.set_title("Local variable risk waterfall plot", fontsize=12, weight="bold")
    lo = max(0.0, min([baseline, final] + starts) - 0.05)
    hi = min(1.0, max([baseline, final] + [s + w for s, w in zip(starts, widths)]) + 0.05)
    if hi - lo < 0.1:
        hi = min(1.0, lo + 0.1)
    ax.set_xlim(lo, hi)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    fig.tight_layout()
    return fig


# Load artifacts
model_path = find_file(MODEL_FILE, ".joblib")
info_path = find_file(INFO_FILE, ".json")
summary_path = find_file(SUMMARY_FILE, ".csv")
readme_path = find_file(README_FILE, ".txt")

if model_path is None:
    stop_app("未找到模型文件。请将 best_model_bundle.joblib 放在 app.py 同一目录。")

try:
    bundle = load_joblib(str(model_path))
except Exception as e:
    stop_app(f"模型加载失败：{e}")

info = {}
if info_path is not None:
    try:
        info = load_json(str(info_path))
    except Exception as e:
        st.warning(f"best_model_info.json 读取失败：{e}")

summary_df = pd.DataFrame()
if summary_path is not None:
    try:
        summary_df = load_csv(str(summary_path))
    except Exception:
        summary_df = pd.DataFrame()

readme_text = ""
if readme_path is not None:
    readme_text = load_text(str(readme_path))

model = extract_model(bundle)
if model is None:
    stop_app("模型文件中未找到 best_model/model/pipeline 等可预测对象。")

scaler = get_value(bundle, info, "scaler", None)
required_features, scaler_features, model_features = get_feature_sets(bundle, info, model, scaler)

if not required_features:
    stop_app("未读取到模型变量名。请检查 joblib 或 best_model_info.json。")

best_model_name = get_value(bundle, info, "best_model_name", model.__class__.__name__)
target_name = get_value(bundle, info, "target", get_value(bundle, info, "target_name", "Depression Status"))
best_params = get_value(bundle, info, "best_params", {})
performance = info.get("performance", {}) if isinstance(info, dict) else {}
internal_auc = get_value(bundle, info, "internal_test_auc", None)
external_auc = performance.get("AUC_External", None) if isinstance(performance, dict) else None
default_threshold = float(get_value(bundle, info, "optimal_threshold", performance.get("Threshold", 0.5) if isinstance(performance, dict) else 0.5))


# Sidebar: title + manual input
st.sidebar.markdown("### 🧠 Depression Predictor")
st.sidebar.markdown("**For Older Patients with Chronic Illness**")
st.sidebar.caption("Online prediction tool based on the final machine-learning model.")

threshold = st.sidebar.slider(
    "Risk threshold",
    min_value=0.0,
    max_value=1.0,
    value=float(default_threshold),
    step=0.001,
)

st.sidebar.divider()
st.sidebar.markdown("### Input variables")

manual_values: Dict[str, float] = {}
for feature in required_features:
    default = default_for_feature(feature)
    # Binary-looking variables use selectbox; continuous variables use number input/slider.
    lower_name = feature.lower()
    if any(k in lower_name for k in ["gender", "rural", "partnered", "drinking", "reside", "internet", "club", "charity", "investment", "training", "help", "cards", "chess", "mahjong", "organization", "cared", "friends"]):
        manual_values[feature] = float(st.sidebar.selectbox(feature, options=[0, 1], index=int(default) if default in [0, 1] else 0, help=help_for_feature(feature)))
    elif "sleep" in lower_name:
        manual_values[feature] = float(st.sidebar.slider(feature, 0.0, 15.0, default, 0.5, help=help_for_feature(feature)))
    elif "cognition" in lower_name:
        manual_values[feature] = float(st.sidebar.number_input(feature, min_value=0.0, max_value=100.0, value=default, step=1.0, help=help_for_feature(feature)))
    elif "satisfaction" in lower_name or "adl" in lower_name or "iadl" in lower_name:
        manual_values[feature] = float(st.sidebar.number_input(feature, value=default, step=1.0, help=help_for_feature(feature)))
    else:
        manual_values[feature] = float(st.sidebar.number_input(feature, value=default, step=1.0, help=help_for_feature(feature)))

st.sidebar.divider()
st.sidebar.caption("The coding of variables should be consistent with the training dataset.")


# Main
st.markdown('<div class="main-title">Depression Predictor for Older Patients with Chronic Illness</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Manual prediction, local risk waterfall plot, model summary, and batch CSV prediction.</div>', unsafe_allow_html=True)

metric_cols = st.columns(4)
metric_cols[0].metric("Best model", str(best_model_name))
metric_cols[1].metric("Internal AUC", "N/A" if internal_auc is None else f"{float(internal_auc):.3f}")
metric_cols[2].metric("External AUC", "N/A" if external_auc is None else f"{float(external_auc):.3f}")
metric_cols[3].metric("Threshold", f"{threshold:.3f}")

tab_prob, tab_waterfall, tab_batch, tab_model, tab_deploy = st.tabs([
    "Probability of Depression",
    "Local Waterfall",
    "Batch Prediction",
    "Model Information",
    "Deployment",
])

# Always compute the sidebar prediction
try:
    current_row = build_input_df(manual_values, required_features)
    current_result = predict_df(current_row, model, scaler, required_features, scaler_features, model_features, threshold)
    pred_prob = float(current_result.loc[0, "Predicted_Probability"])
    pred_label = int(current_result.loc[0, "Predicted_Label"])
    pred_group = str(current_result.loc[0, "Risk_Group"])
except Exception as e:
    pred_prob, pred_label, pred_group = np.nan, -1, "Prediction failed"
    prediction_error = str(e)
else:
    prediction_error = ""

reference_values = {f: default_for_feature(f) for f in required_features}

with tab_prob:
    st.subheader("Probability of Depression")
    if prediction_error:
        st.error(f"Prediction failed: {prediction_error}")
    else:
        left, right = st.columns([1, 1])
        with left:
            st.markdown('<div class="block-card">', unsafe_allow_html=True)
            st.metric("Predicted probability", f"{pred_prob:.4f}")
            st.progress(min(max(pred_prob, 0.0), 1.0))
            if pred_label == 1:
                st.markdown(f'<div class="risk-high">Classification: {pred_group}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="risk-low">Classification: {pred_group}</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with right:
            st.markdown("#### Current input")
            st.dataframe(current_row.T.rename(columns={0: "Value"}), use_container_width=True)

with tab_waterfall:
    st.subheader("Local variable risk waterfall plot")
    st.caption("This plot shows how each variable changes the predicted risk from a reference profile to the current input profile.")
    if prediction_error:
        st.error(f"Waterfall plot failed: {prediction_error}")
    else:
        try:
            contrib_df = local_contributions(manual_values, reference_values, model, scaler, required_features, scaler_features, model_features)
            baseline = float(contrib_df["Baseline_Probability"].iloc[0])
            fig = plot_waterfall(contrib_df, baseline, pred_prob, top_n=12)
            if fig is not None:
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            show = contrib_df.copy()
            for c in ["Baseline_Probability", "Feature_Only_Probability", "Risk_Contribution"]:
                show[c] = show[c].astype(float).round(6)
            st.markdown("#### Variable risk contribution table")
            st.dataframe(show, use_container_width=True, hide_index=True)
            st.download_button(
                "Download contribution table",
                data=show.to_csv(index=False).encode("utf-8-sig"),
                file_name="local_waterfall_contributions.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Waterfall plot failed: {e}")

with tab_batch:
    st.subheader("Batch CSV prediction")
    st.write("The uploaded CSV must contain the following columns:")
    st.code(", ".join(required_features), language="text")

    template = pd.DataFrame([{f: default_for_feature(f) for f in required_features}])
    st.download_button(
        "Download CSV template",
        data=template.to_csv(index=False).encode("utf-8-sig"),
        file_name="prediction_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is not None:
        try:
            input_df = pd.read_csv(uploaded)
            result_df = predict_df(input_df, model, scaler, required_features, scaler_features, model_features, threshold)
            st.success("Prediction completed.")
            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                "Download prediction results",
                data=result_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="prediction_results.csv",
                mime="text/csv",
            )
            dist = result_df["Predicted_Label"].value_counts().rename_axis("Predicted_Label").reset_index(name="Count")
            st.bar_chart(dist.set_index("Predicted_Label"))
        except Exception as e:
            st.error(f"Batch prediction failed: {e}")

with tab_model:
    st.subheader("Best model and parameters")
    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.markdown("#### Best parameters")
        if isinstance(best_params, dict) and best_params:
            st.dataframe(pd.DataFrame([{"Parameter": k, "Value": str(v)} for k, v in best_params.items()]), use_container_width=True, hide_index=True)
        else:
            st.info("No best_params found.")

        if performance:
            st.markdown("#### Performance")
            st.dataframe(pd.DataFrame([{"Metric": k, "Value": v} for k, v in performance.items()]), use_container_width=True, hide_index=True)

    with col_b:
        st.markdown("#### Required input features")
        st.dataframe(pd.DataFrame({"Feature": required_features}), use_container_width=True, hide_index=True)
        st.markdown("#### Final model features")
        st.dataframe(pd.DataFrame({"Feature": model_features}), use_container_width=True, hide_index=True)

    if not summary_df.empty:
        st.markdown("#### Summary CSV")
        st.dataframe(summary_df, use_container_width=True)

with tab_deploy:
    st.subheader("Deployment")
    st.markdown(
        """
**Local deployment**

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Recommended GitHub repository structure**

```text
HRS_Model_App/
├── app.py
├── best_model_bundle.joblib
├── best_model_info.json
├── best_model_summary.csv
├── best_model_readme.txt
├── requirements.txt
└── README.md
```

After uploading the repository to GitHub, deploy it with Streamlit Community Cloud and set the main file path to `app.py`.
        """
    )

    if readme_text:
        st.markdown("#### Model readme")
        st.text(readme_text)

st.caption("Abbreviations: AUC, area under the receiver operating characteristic curve. The waterfall plot is a model-agnostic local risk contribution display.")
