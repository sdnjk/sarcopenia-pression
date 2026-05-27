# app_streamlit_best_model.py
# Streamlit 网页部署版：最优模型展示 + 最优参数展示 + CSV 批量预测
#
# 正确运行方式：
#   streamlit run app_streamlit_best_model.py
#
# 注意：不要直接点击 PyCharm/VSCode 的 Run Python，否则可能出现 ScriptRunContext 警告。
#
# 建议把以下 4 个文件与本 app 放在同一文件夹：
#   best_model_bundle.joblib
#   best_model_info.json
#   best_model_summary.csv
#   best_model_readme.txt
#
# 如果文件名不是标准名，本程序也会自动读取当前目录下第一个 .joblib/.json/.csv/.txt 文件。

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


# =========================
# 页面配置
# =========================
st.set_page_config(
    page_title="最优模型在线预测系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================
# 基础路径
# =========================
APP_DIR = Path(__file__).resolve().parent

DEFAULT_MODEL_FILE = "best_model_bundle.joblib"
DEFAULT_INFO_FILE = "best_model_info.json"
DEFAULT_SUMMARY_FILE = "best_model_summary.csv"
DEFAULT_README_FILE = "best_model_readme.txt"


# =========================
# 工具函数
# =========================
def stop_app(message: str) -> None:
    """在 Streamlit 中停止；在普通 Python 裸运行时直接退出，避免后续变量未定义。"""
    st.error(message)
    try:
        st.stop()
    except Exception:
        sys.exit(message)


def find_file(default_name: str, suffix: str) -> Optional[Path]:
    """优先读取标准文件名；若不存在，则自动查找同目录下相同后缀文件。"""
    standard = APP_DIR / default_name
    if standard.exists():
        return standard

    candidates = sorted(APP_DIR.glob(f"*{suffix}"))
    return candidates[0] if candidates else None


def load_json_file(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv_file(path: Optional[Path]) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def load_text_file(path: Optional[Path]) -> str:
    if path is None or not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return path.read_text(errors="ignore")


@st.cache_resource
def cached_load_joblib(model_path_str: str) -> Any:
    return joblib.load(model_path_str)


@st.cache_data
def cached_load_json(info_path_str: str) -> Dict[str, Any]:
    return load_json_file(Path(info_path_str))


@st.cache_data
def cached_load_csv(summary_path_str: str) -> pd.DataFrame:
    return load_csv_file(Path(summary_path_str))


@st.cache_data
def cached_load_text(readme_path_str: str) -> str:
    return load_text_file(Path(readme_path_str))


def get_value(bundle: Any, info: Dict[str, Any], key: str, default: Any = None) -> Any:
    """同时兼容 bundle 是 dict 或 sklearn 模型对象的情况。"""
    if isinstance(bundle, dict) and key in bundle:
        return bundle[key]
    if isinstance(info, dict) and key in info:
        return info[key]
    return default


def as_float(value: Any, default: float = 0.5) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def extract_model(bundle: Any, info: Dict[str, Any]) -> Any:
    """兼容两种保存方式：
    1）bundle 是 dict，里面有 best_model/model/pipeline；
    2）bundle 本身就是模型对象。
    """
    if isinstance(bundle, dict):
        for key in ["best_model", "model", "pipeline", "estimator", "clf", "classifier"]:
            if key in bundle and bundle[key] is not None:
                return bundle[key]
        return None
    return bundle


def extract_selected_features(bundle: Any, info: Dict[str, Any]) -> List[str]:
    for key in ["selected_features", "feature_names", "features", "input_features", "model_features"]:
        value = get_value(bundle, info, key, None)
        if value is not None:
            if isinstance(value, str):
                return [x.strip() for x in value.split(",") if x.strip()]
            return list(value)
    return []


def prepare_features(df: pd.DataFrame, selected_features: List[str]) -> pd.DataFrame:
    missing = [c for c in selected_features if c not in df.columns]
    if missing:
        raise ValueError("上传文件缺少以下特征列：" + "、".join(missing))

    X = df[selected_features].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    if X.isna().any().any():
        bad_cols = X.columns[X.isna().any()].tolist()
        raise ValueError("以下列存在缺失值或无法转为数字：" + "、".join(bad_cols))

    return X


def predict_dataframe(
    df: pd.DataFrame,
    model: Any,
    scaler: Any,
    selected_features: List[str],
    threshold: float,
) -> pd.DataFrame:
    X = prepare_features(df, selected_features)

    if scaler is not None:
        X_pred = scaler.transform(X)
    else:
        X_pred = X

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(X_pred)[:, 1]
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X_pred)
        probability = 1 / (1 + np.exp(-score))
    else:
        raw = model.predict(X_pred)
        probability = np.asarray(raw, dtype=float)

    label = (probability >= threshold).astype(int)

    result = df.copy()
    result["Predicted_Probability"] = probability
    result["Predicted_Label"] = label
    result["Risk_Group"] = np.where(label == 1, "High risk / Positive", "Low risk / Negative")
    return result


def make_template(selected_features: List[str]) -> pd.DataFrame:
    return pd.DataFrame([{feature: 0 for feature in selected_features}])


def predict_probability_from_features(
    feature_values: Dict[str, float],
    model: Any,
    scaler: Any,
    selected_features: List[str],
) -> float:
    """对单个样本输出预测概率。"""
    one_row = pd.DataFrame([{feature: float(feature_values.get(feature, 0.0)) for feature in selected_features}])
    if scaler is not None:
        X_pred = scaler.transform(one_row)
    else:
        X_pred = one_row

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X_pred)[:, 1][0]
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X_pred)[0]
        prob = 1 / (1 + np.exp(-score))
    else:
        raw = model.predict(X_pred)[0]
        prob = float(raw)

    return float(prob)


def build_manual_input_dataframe(manual_values: Dict[str, float], selected_features: List[str]) -> pd.DataFrame:
    """把手动输入整理成与批量预测一致的数据结构。"""
    return pd.DataFrame([{feature: float(manual_values.get(feature, 0.0)) for feature in selected_features}])


def calculate_waterfall_contributions(
    current_values: Dict[str, float],
    reference_values: Dict[str, float],
    model: Any,
    scaler: Any,
    selected_features: List[str],
) -> pd.DataFrame:
    """模型无关的变量风险贡献估计。

    计算思路：
    - 先计算参考样本的预测概率 baseline_probability；
    - 再逐个变量替换为当前输入值，计算概率变化；
    - 概率变化 > 0 表示该变量让风险升高，< 0 表示该变量让风险降低。
    """
    baseline_probability = predict_probability_from_features(
        reference_values,
        model=model,
        scaler=scaler,
        selected_features=selected_features,
    )

    rows = []
    for feature in selected_features:
        tmp_values = dict(reference_values)
        tmp_values[feature] = float(current_values.get(feature, 0.0))
        tmp_probability = predict_probability_from_features(
            tmp_values,
            model=model,
            scaler=scaler,
            selected_features=selected_features,
        )
        contribution = tmp_probability - baseline_probability
        rows.append(
            {
                "Feature": feature,
                "Input_Value": float(current_values.get(feature, 0.0)),
                "Reference_Value": float(reference_values.get(feature, 0.0)),
                "Baseline_Probability": baseline_probability,
                "Feature_Only_Probability": tmp_probability,
                "Risk_Contribution": contribution,
                "Direction": "Increase risk" if contribution >= 0 else "Decrease risk",
            }
        )

    contrib_df = pd.DataFrame(rows)
    contrib_df = contrib_df.reindex(contrib_df["Risk_Contribution"].abs().sort_values(ascending=False).index)
    return contrib_df.reset_index(drop=True)


def plot_waterfall(
    contrib_df: pd.DataFrame,
    baseline_probability: float,
    final_probability: float,
    max_features: int = 15,
):
    """绘制常规瀑布图：从基线风险开始，展示每个变量带来的风险变化。"""
    show_df = contrib_df.head(max_features).copy()
    if show_df.empty:
        return None

    labels = ["Baseline"] + show_df["Feature"].tolist() + ["Final"]
    deltas = [baseline_probability] + show_df["Risk_Contribution"].tolist() + [final_probability]

    running = baseline_probability
    starts = [0.0]
    widths = [baseline_probability]

    for contribution in show_df["Risk_Contribution"]:
        if contribution >= 0:
            starts.append(running)
            widths.append(contribution)
        else:
            starts.append(running + contribution)
            widths.append(abs(contribution))
        running += contribution

    starts.append(0.0)
    widths.append(final_probability)

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.8), 5.5))
    x = np.arange(len(labels))

    bar_colors = []
    for i, label in enumerate(labels):
        if i == 0 or i == len(labels) - 1:
            bar_colors.append("gray")
        else:
            bar_colors.append("red" if show_df.iloc[i - 1]["Risk_Contribution"] >= 0 else "green")

    ax.bar(x, widths, bottom=starts, color=bar_colors, edgecolor="black", alpha=0.75)

    cumulative = baseline_probability
    for i, contribution in enumerate(show_df["Risk_Contribution"], start=1):
        next_cumulative = cumulative + contribution
        ax.plot([i - 1, i], [cumulative, cumulative], linestyle="--", linewidth=1)
        ax.text(
            i,
            starts[i] + widths[i] / 2,
            f"{contribution:+.3f}",
            ha="center",
            va="center",
            fontsize=9,
        )
        cumulative = next_cumulative

    ax.text(0, baseline_probability, f"{baseline_probability:.3f}", ha="center", va="bottom")
    ax.text(len(labels) - 1, final_probability, f"{final_probability:.3f}", ha="center", va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Predicted probability / risk")
    ax.set_title("Variable Risk Waterfall Plot")
    ax.set_ylim(0, min(1.0, max(0.05, max(starts) + max(widths) + 0.08)))
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig


# =========================
# 加载文件
# =========================
model_path = find_file(DEFAULT_MODEL_FILE, ".joblib")
info_path = find_file(DEFAULT_INFO_FILE, ".json")
summary_path = find_file(DEFAULT_SUMMARY_FILE, ".csv")
readme_path = find_file(DEFAULT_README_FILE, ".txt")

if model_path is None:
    stop_app(
        "未找到模型文件。请把 best_model_bundle.joblib 或任意 .joblib 文件放到 app_streamlit_best_model.py 同一目录。"
    )

try:
    bundle = cached_load_joblib(str(model_path))
except Exception as e:
    stop_app(f"模型文件加载失败：{e}")

try:
    info = cached_load_json(str(info_path)) if info_path else {}
except Exception as e:
    st.warning(f"JSON 信息文件读取失败，页面将继续运行：{e}")
    info = {}

summary_df = cached_load_csv(str(summary_path)) if summary_path else pd.DataFrame()
readme_text = cached_load_text(str(readme_path)) if readme_path else ""


# =========================
# 提取模型信息
# =========================
model = extract_model(bundle, info)
scaler = get_value(bundle, info, "scaler", None)

best_model_name = get_value(bundle, info, "best_model_name", None)
if best_model_name is None and model is not None:
    best_model_name = model.__class__.__name__
best_model_name = best_model_name or "Unknown"

best_params = get_value(bundle, info, "best_params", {})
selected_features = extract_selected_features(bundle, info)

target_name = get_value(bundle, info, "target", get_value(bundle, info, "target_name", "Target"))
internal_auc = get_value(bundle, info, "internal_test_auc", get_value(bundle, info, "test_auc", None))
best_cv_auc = get_value(bundle, info, "best_cv_auc", get_value(bundle, info, "cv_auc", None))
default_threshold = as_float(get_value(bundle, info, "optimal_threshold", get_value(bundle, info, "threshold", 0.5)), 0.5)

if model is None:
    stop_app("模型文件中未找到可用于预测的模型对象。请检查 joblib 中是否包含 best_model/model/pipeline。")

if not selected_features:
    stop_app("未找到 selected_features。请在 best_model_info.json 或 joblib 中保存入模特征列表。")


# =========================
# 侧边栏
# =========================
st.sidebar.title("📌 系统信息")
st.sidebar.write(f"**模型文件：** `{model_path.name}`")
if info_path:
    st.sidebar.write(f"**信息文件：** `{info_path.name}`")
st.sidebar.write(f"**最优模型：** {best_model_name}")
st.sidebar.write(f"**预测目标：** {target_name}")

threshold = st.sidebar.slider(
    "分类阈值",
    min_value=0.0,
    max_value=1.0,
    value=float(default_threshold),
    step=0.001,
    help="预测概率 ≥ 阈值时，输出为 Positive / High risk。",
)

st.sidebar.divider()
st.sidebar.caption("请将 app.py、joblib、json、csv、txt 放在同一目录后运行。")


# =========================
# 页面主体
# =========================
st.title("📊 最优模型在线预测系统")
st.caption("展示最优模型、最优参数，支持手动输入预测、CSV 批量预测，并提供单样本变量风险瀑布图。")

col1, col2, col3, col4 = st.columns(4)
col1.metric("最优模型", str(best_model_name))
col2.metric("Internal Test AUC", "N/A" if internal_auc is None else f"{float(internal_auc):.3f}")
col3.metric("Best CV AUC", "N/A" if best_cv_auc is None else f"{float(best_cv_auc):.3f}")
col4.metric("当前阈值", f"{threshold:.3f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["模型概览", "手动预测", "批量预测", "输入模板", "部署说明"])


# =========================
# Tab 1：模型概览
# =========================
with tab1:
    st.subheader("最优模型与参数")

    left, right = st.columns([1, 1])

    with left:
        st.markdown("#### 最优参数")
        if isinstance(best_params, dict) and len(best_params) > 0:
            params_df = pd.DataFrame(
                [{"Parameter": k, "Value": str(v)} for k, v in best_params.items()]
            )
            st.dataframe(params_df, use_container_width=True, hide_index=True)
        else:
            st.info("未读取到 best_params。")

    with right:
        st.markdown("#### 入模特征")
        st.dataframe(
            pd.DataFrame({"Feature": selected_features}),
            use_container_width=True,
            hide_index=True,
        )

    if not summary_df.empty:
        st.markdown("#### 模型摘要文件")
        st.dataframe(summary_df, use_container_width=True)

    performance = info.get("performance", {}) if isinstance(info, dict) else {}
    if performance:
        st.markdown("#### 性能指标")
        perf_df = pd.DataFrame([{"Metric": k, "Value": v} for k, v in performance.items()])
        st.dataframe(perf_df, use_container_width=True, hide_index=True)


# =========================
# Tab 2：手动预测
# =========================
with tab2:
    st.subheader("手动输入变量进行单样本预测")
    st.write("请在下方输入各变量数值，点击按钮后输出预测概率、预测标签，并展示变量风险瀑布图。")

    with st.expander("入模变量列表", expanded=False):
        st.code(", ".join(selected_features), language="text")

    manual_values: Dict[str, float] = {}
    reference_values: Dict[str, float] = {}

    st.markdown("#### 变量输入")
    input_cols = st.columns(2)
    for idx, feature in enumerate(selected_features):
        with input_cols[idx % 2]:
            manual_values[feature] = st.number_input(
                label=feature,
                value=0.0,
                step=1.0,
                format="%.6f",
                key=f"manual_{feature}",
                help="请输入该变量的实际取值。",
            )

    with st.expander("瀑布图参考值设置", expanded=False):
        st.caption("参考值用于计算每个变量对风险的增减贡献。默认全部为 0；如有临床/业务基线值，可手动修改。")
        ref_cols = st.columns(2)
        for idx, feature in enumerate(selected_features):
            with ref_cols[idx % 2]:
                reference_values[feature] = st.number_input(
                    label=f"{feature} 参考值",
                    value=0.0,
                    step=1.0,
                    format="%.6f",
                    key=f"reference_{feature}",
                )

    run_manual_prediction = st.button("开始预测", type="primary", use_container_width=True)

    if run_manual_prediction:
        try:
            manual_df = build_manual_input_dataframe(manual_values, selected_features)
            manual_result = predict_dataframe(
                manual_df,
                model=model,
                scaler=scaler,
                selected_features=selected_features,
                threshold=threshold,
            )

            predicted_probability = float(manual_result.loc[0, "Predicted_Probability"])
            predicted_label = int(manual_result.loc[0, "Predicted_Label"])
            risk_group = str(manual_result.loc[0, "Risk_Group"])

            m1, m2, m3 = st.columns(3)
            m1.metric("预测概率 / 风险值", f"{predicted_probability:.4f}")
            m2.metric("预测标签", str(predicted_label))
            m3.metric("风险分组", risk_group)

            st.markdown("#### 单样本预测结果")
            st.dataframe(manual_result, use_container_width=True, hide_index=True)

            st.markdown("#### 变量风险瀑布图")
            contrib_df = calculate_waterfall_contributions(
                current_values=manual_values,
                reference_values=reference_values,
                model=model,
                scaler=scaler,
                selected_features=selected_features,
            )
            baseline_probability = float(contrib_df["Baseline_Probability"].iloc[0])
            fig = plot_waterfall(
                contrib_df=contrib_df,
                baseline_probability=baseline_probability,
                final_probability=predicted_probability,
                max_features=min(15, len(selected_features)),
            )
            if fig is not None:
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            st.caption(
                "说明：瀑布图为模型无关的单变量风险贡献展示，表示每个变量从参考值变为当前输入值时，预测概率相对基线风险的变化。"
            )

            st.markdown("#### 变量风险贡献表")
            show_contrib_df = contrib_df.copy()
            for col in ["Baseline_Probability", "Feature_Only_Probability", "Risk_Contribution"]:
                show_contrib_df[col] = show_contrib_df[col].astype(float).round(6)
            st.dataframe(show_contrib_df, use_container_width=True, hide_index=True)

            manual_csv = manual_result.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="下载本次手动预测结果 CSV",
                data=manual_csv,
                file_name="manual_prediction_result.csv",
                mime="text/csv",
            )

            contrib_csv = show_contrib_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="下载变量风险贡献 CSV",
                data=contrib_csv,
                file_name="manual_prediction_waterfall_contributions.csv",
                mime="text/csv",
            )

        except Exception as e:
            st.error(f"手动预测失败：{e}")
    else:
        st.info("输入变量后点击“开始预测”。")


# =========================
# Tab 3：批量预测
# =========================
with tab3:
    st.subheader("上传 CSV 批量预测")
    st.write("上传文件必须包含以下特征列：")
    st.code(", ".join(selected_features), language="text")

    uploaded_file = st.file_uploader("上传待预测 CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            st.markdown("#### 上传数据预览")
            st.dataframe(input_df.head(20), use_container_width=True)

            result_df = predict_dataframe(
                input_df,
                model=model,
                scaler=scaler,
                selected_features=selected_features,
                threshold=threshold,
            )

            st.success("预测完成。")
            st.markdown("#### 预测结果")
            st.dataframe(result_df, use_container_width=True)

            csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="下载预测结果 CSV",
                data=csv_bytes,
                file_name="prediction_results.csv",
                mime="text/csv",
            )

            st.markdown("#### 预测标签分布")
            dist = (
                result_df["Predicted_Label"]
                .value_counts()
                .rename_axis("Predicted_Label")
                .reset_index(name="Count")
            )
            st.bar_chart(dist.set_index("Predicted_Label"))

        except Exception as e:
            st.error(f"预测失败：{e}")
    else:
        st.info("上传 CSV 后将在这里显示预测结果。")


# =========================
# Tab 4：输入模板
# =========================
with tab4:
    st.subheader("CSV 输入模板")
    template_df = make_template(selected_features)
    st.dataframe(template_df, use_container_width=True, hide_index=True)

    template_bytes = template_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="下载输入模板 CSV",
        data=template_bytes,
        file_name="prediction_template.csv",
        mime="text/csv",
    )

    st.warning("模板中的 0 只是占位示例，正式预测前请替换为真实变量值。")


# =========================
# Tab 5：部署说明
# =========================
with tab5:
    st.subheader("部署说明")

    st.markdown(
        """
**本地运行：**

```bash
pip install streamlit pandas numpy scikit-learn joblib matplotlib
streamlit run app_streamlit_best_model.py
```

**推荐目录结构：**

```text
project/
├── app_streamlit_best_model.py
├── best_model_bundle.joblib
├── best_model_info.json
├── best_model_summary.csv
└── best_model_readme.txt
```

**requirements.txt：**

```text
streamlit
pandas
numpy
scikit-learn
joblib
matplotlib
```
        """
    )

    if readme_text:
        st.markdown("#### 模型说明文件")
        st.text(readme_text)
