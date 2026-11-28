# 汇总表

`tables/` 集中放置供阅读、筛选和论文写作使用的表格：

- `论文关键对比.xlsx`：最终蒸馏方法及两条深度主干路线需要报告的关键对比。
- `全部实验总表_补全版.xlsx`：18,376 条指标、实验参数和逐轮训练记录，追溯到 667 份原始结果文件。
- `全部实验数据.csv`：同一批完整记录的 CSV 版本。
- `tables/provenance/`：数据提取结果、来源哈希和原有表格校验记录。

表格内的来源路径相对项目根目录。原始记录仍在 `runs/`，整理没有重算实验数据，也没有重新生成或覆盖人工编辑的表格。

更新总表时，依次运行 `scripts/collect_experiment_master.py` 和 `scripts/export_experiment_master.py`。XLSX 导出需要安装有 openpyxl 的 Python 环境。重新导出会覆盖目标同名文件，手工改表后应先另存。
