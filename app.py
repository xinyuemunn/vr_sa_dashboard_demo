# -*- coding: utf-8 -*-
"""VR安全培训态势感知诊断看板"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

APP_TITLE = "VR安全培训态势感知诊断看板"
DATA_PATH = Path(__file__).parent / "vr_hazard_sample.csv"


DEFAULT_DATA = [
    {
        "hazard_id": 1,
        "hazard_type": "Hit by falling objects",
        "hazard_label": "高处坠物风险",
        "hazard_nature": "Static / Distant",
        "accuracy": 50,
        "ttff": 5.625,
        "decision_time": 9.171,
        "gap_time": 3.546,
        "description": "Worker is looking down while steel bars protrude above.",
        "training_issue": "静态且远距离风险不易被快速注意，用户更容易关注工人或移动目标。",
    },
    {
        "hazard_id": 2,
        "hazard_type": "Fall down without safety equipment",
        "hazard_label": "无防护高处坠落风险",
        "hazard_nature": "Human / Visible",
        "accuracy": 100,
        "ttff": 2.034,
        "decision_time": 4.965,
        "gap_time": 2.931,
        "description": "Worker is climbing a ladder without safety protection.",
        "training_issue": "危险目标与工人行为强相关，较容易被快速识别。",
    },
    {
        "hazard_id": 3,
        "hazard_type": "Struck by moving equipment",
        "hazard_label": "移动设备撞击风险",
        "hazard_nature": "Dynamic / Moving Object",
        "accuracy": 100,
        "ttff": 2.483,
        "decision_time": 5.457,
        "gap_time": 2.974,
        "description": "A construction vehicle is approaching a worker from behind.",
        "training_issue": "移动物体具有较强视觉显著性，用户能较快发现风险。",
    },
    {
        "hazard_id": 4,
        "hazard_type": "Tripping by object on the ground",
        "hazard_label": "地面绊倒风险",
        "hazard_nature": "Static / Ground-level",
        "accuracy": 75,
        "ttff": 3.363,
        "decision_time": 7.886,
        "gap_time": 4.523,
        "description": "Worker is walking with materials while steel bars are underfoot.",
        "training_issue": "用户对施工现场地面风险不熟悉，注意到风险后仍需要更长理解时间。",
    },
]


SUGGESTIONS = {
    "Hit by falling objects": "强化静态远距离风险的视觉提示，例如高处危险物边缘高亮、动态闪烁标识和视线引导箭头。",
    "Fall down without safety equipment": "保留当前场景作为基础训练任务，并用于新手快速建立安全规则意识。",
    "Struck by moving equipment": "增加移动设备接近方向、速度和盲区提示，训练用户对动态风险的持续监测能力。",
    "Tripping by object on the ground": "增加地面 AOI 提示、路径预警和低位风险识别训练，降低新手对施工场景不熟悉导致的遗漏。",
}


def get_default_data() -> pd.DataFrame:
    return pd.DataFrame(DEFAULT_DATA)


def load_data(uploaded_file=None) -> pd.DataFrame:
    required_cols = {
        "hazard_id",
        "hazard_type",
        "hazard_label",
        "hazard_nature",
        "accuracy",
        "ttff",
        "decision_time",
        "gap_time",
        "description",
        "training_issue",
    }

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
            if required_cols.issubset(df.columns):
                return df
            st.warning("上传 CSV 字段不完整，已加载内置示例数据。")
            return get_default_data()
        except Exception as e:
            st.warning(f"上传文件读取失败：{e}，已加载内置示例数据。")
            return get_default_data()

    if DATA_PATH.exists() and DATA_PATH.stat().st_size > 0:
        try:
            df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
            if required_cols.issubset(df.columns):
                return df
        except Exception:
            pass

    return get_default_data()


def minmax(series: pd.Series) -> pd.Series:
    series = series.astype(float)
    if series.max() == series.min():
        return pd.Series([0.0] * len(series), index=series.index)
    return (series - series.min()) / (series.max() - series.min())


def classify_priority(score: float) -> str:
    if score >= 0.65:
        return "P0 高优先级"
    if score >= 0.40:
        return "P1 重点优化"
    return "P2 持续观察"


def compute_risk(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["miss_rate"] = 1 - work["accuracy"] / 100
    work["ttff_norm"] = minmax(work["ttff"])
    work["decision_norm"] = minmax(work["decision_time"])

    # 作品集 MVP：风险优先级 = 低准确率 + 长感知时间 + 长决策时间
    work["risk_priority_index"] = (
        0.45 * work["miss_rate"]
        + 0.30 * work["ttff_norm"]
        + 0.25 * work["decision_norm"]
    )

    work["priority"] = work["risk_priority_index"].apply(classify_priority)
    work["strategy_suggestion"] = work["hazard_type"].map(SUGGESTIONS)
    return work


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🥽", layout="wide")

    st.title(f"🥽 {APP_TITLE}")
    st.caption(
        "基于 VR 施工安全培训实验，将危险识别准确率、TTFF 与 Decision Time 转化为体验诊断与训练优化看板。"
    )

    st.sidebar.header("数据输入")
    uploaded_file = st.sidebar.file_uploader("上传 VR 危险识别数据 CSV", type=["csv"])
    df = load_data(uploaded_file)
    df = compute_risk(df)

    st.sidebar.markdown("### 指标说明")
    st.sidebar.markdown(
        """
        - **Accuracy**：危险识别准确率  
        - **TTFF**：Time to First Fixation，反映 Level 1 SA 感知速度  
        - **Decision Time**：从任务开始到做出判断的时间  
        - **Gap Time**：首次注视后到决策之间的时间差  
        - **Risk Priority Index**：用于排序训练优化优先级
        """
    )

    st.header("1. 总览指标")

    avg_accuracy = df["accuracy"].mean()
    avg_ttff = df["ttff"].mean()
    avg_decision = df["decision_time"].mean()
    p0_count = (df["priority"] == "P0 高优先级").sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("平均识别准确率", f"{avg_accuracy:.1f}%")
    c2.metric("平均 TTFF", f"{avg_ttff:.2f}s")
    c3.metric("平均决策时间", f"{avg_decision:.2f}s")
    c4.metric("P0 高优先级场景", int(p0_count))

    st.divider()

    st.header("2. 危险场景表现分析")

    left, right = st.columns(2)

    with left:
        fig_acc = px.bar(
            df.sort_values("accuracy"),
            x="hazard_label",
            y="accuracy",
            color="priority",
            text="accuracy",
            title="危险识别准确率",
            labels={"hazard_label": "危险类型", "accuracy": "Accuracy (%)"},
        )
        fig_acc.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
        fig_acc.update_layout(yaxis=dict(range=[0, 110]), height=420)
        st.plotly_chart(fig_acc, use_container_width=True)

    with right:
        time_df = df.melt(
            id_vars=["hazard_label"],
            value_vars=["ttff", "decision_time"],
            var_name="metric",
            value_name="time",
        )
        fig_time = px.bar(
            time_df,
            x="hazard_label",
            y="time",
            color="metric",
            barmode="group",
            title="TTFF 与 Decision Time 对比",
            labels={"hazard_label": "危险类型", "time": "Time (s)", "metric": "指标"},
        )
        fig_time.update_layout(height=420)
        st.plotly_chart(fig_time, use_container_width=True)

    st.divider()

    st.header("3. 风险优先级诊断")

    risk_sorted = df.sort_values("risk_priority_index", ascending=False)

    fig_risk = px.bar(
        risk_sorted,
        x="hazard_label",
        y="risk_priority_index",
        color="priority",
        text=risk_sorted["risk_priority_index"].round(2),
        title="训练优化优先级排序",
        labels={"hazard_label": "危险类型", "risk_priority_index": "Risk Priority Index"},
        hover_data=["accuracy", "ttff", "decision_time", "gap_time", "hazard_nature"],
    )
    fig_risk.update_traces(textposition="outside")
    fig_risk.update_layout(height=420)
    st.plotly_chart(fig_risk, use_container_width=True)

    st.subheader("优先优化场景解释")

    for _, row in risk_sorted.iterrows():
        st.markdown(
            f"""
            **{row['priority']}｜{row['hazard_label']}**  
            Accuracy: {row['accuracy']}%；TTFF: {row['ttff']}s；Decision Time: {row['decision_time']}s；Gap Time: {row['gap_time']}s  
            体验问题：{row['training_issue']}  
            优化建议：{row['strategy_suggestion']}
            """
        )

    st.divider()

    st.header("4. 感知速度 × 准确率二维分析")

    fig_scatter = px.scatter(
        df,
        x="ttff",
        y="accuracy",
        size="decision_time",
        color="priority",
        hover_name="hazard_label",
        hover_data=["hazard_type", "hazard_nature", "gap_time"],
        title="TTFF 与识别准确率关系",
        labels={
            "ttff": "TTFF (s)",
            "accuracy": "Accuracy (%)",
            "decision_time": "Decision Time",
        },
    )
    fig_scatter.update_layout(height=480)
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()

    st.header("5. 数据明细")

    show_df = df[
        [
            "hazard_id",
            "hazard_label",
            "hazard_type",
            "hazard_nature",
            "accuracy",
            "ttff",
            "decision_time",
            "gap_time",
            "priority",
            "risk_priority_index",
            "strategy_suggestion",
        ]
    ].copy()
    show_df["risk_priority_index"] = show_df["risk_priority_index"].round(3)

    st.dataframe(show_df, use_container_width=True, hide_index=True)

    with st.expander("项目定位说明"):
        st.markdown(
            """
            该 Dashboard 是作品集 MVP，不是完整科研分析系统。  
            它的作用是将 VR 眼动实验中的聚合结果转化为可读的产品体验诊断工具：

            - 帮助识别哪些危险场景最容易被遗漏；
            - 将 TTFF、Decision Time 转化为体验问题；
            - 将实验发现进一步映射为训练产品中的提示设计、引导机制与反馈策略。
            """
        )


if __name__ == "__main__":
    main()