# VR安全培训态势感知诊断看板

本项目基于 VR 施工安全培训实验，将危险识别准确率、Time to First Fixation (TTFF)、Decision Time 和 Gap Time 转化为轻量级产品体验诊断看板。

## 功能

- 展示不同危险场景的识别准确率
- 对比 TTFF 与 Decision Time
- 计算训练优化优先级
- 输出场景化训练优化建议
- 支持 CSV 上传和内置示例数据

## 技术栈

- Python
- Streamlit
- Pandas
- Plotly
- NumPy

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
