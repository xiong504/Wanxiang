# coursework 目录说明

本目录汇总《随机过程》期末作业第一、二、三题的代码、结果与报告材料。

## 第一题（q1/）

工作流复现：基于路线 B（packages/energy-expert）及 PVOD station00 数据，复现 SeasonalNaive 与 AutoRidge 的滚动评测。

- `run_experiment.py`：运行第一题实验，完成数据清洗、训练内调参、验证选型与测试评估；
- `check_results.py`：复核已保存的预测结果与汇总指标；
- `results/`：验证/测试排名、逐点预测、功率对比图、运行日志与元数据；
- `report/`：排版版实验报告（REPORT.pdf）及图；
- `README.md`、`REPORT.md`：题目说明与实验报告正文；
- `requirements.txt`、`requirements-report.txt`：实验与报告绘制依赖。

## 第二题（q2/）

天气场景对比：比较 SeasonalNaive、AutoRidge 与 DirectRidgeNWP 三种方法，并按 NWP 辐照度波动划分稳定/变化天气场景。

- `run_experiment.py`：运行第二题实验，生成三种方法的验证/测试结果、场景划分、高误差窗口与稳健性检验；
- `results/`：验证排名、测试总体结果、场景指标、逐窗口指标、配对置换检验、高误差窗口图与元数据；
- `README.md`、`REPORT.md`：题目说明与实验报告正文。

## 第三题（q3/）

次日光伏功率预测：在只给预测日前 7 天观测与当日气象预报的约束下，一次输出全天 96 个功率值。

- `solution.py`：最终提交的预测方案（日级辐照度水平修正）；
- `run.py`：课程固定驱动（未修改）；
- `baseline.py`、`analog.py`、`blend_naive.py`：原版基线、相似日与融合对照方法；
- `evaluate.py`、`check_interface.py`、`check_blend.py`、`summarize_blend.py`：四窗口对照评估与接口核验脚本；
- `validation_cases.csv`、`blend_naive_summary.csv`：逐站日评估结果与融合对照汇总；
- `第三题_融合对照实验记录.md`：补充对照实验记录；
- `README.md`：第三题方法、结果与复现说明。

## 综合材料

- `依赖与运行说明.md`：三题运行环境、依赖版本、数据位置、运行命令与随机种子；
- `随机过程期末作业综合报告.docx`：三题综合实验报告，含小组账号、仓库地址、成员贡献、工作流复现、对比实验、误差分析与自主研究结论；
- `随机过程期末作业汇报.pptx`：期末汇报 PPT（18 页，覆盖题目介绍、工作流复现、天气场景对比与次日功率预测）。