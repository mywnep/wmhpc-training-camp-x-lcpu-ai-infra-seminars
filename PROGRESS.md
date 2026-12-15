# 并行计算学习进度

更新于 2026-12-15。当前仓库分支为 `assignment02`。先读 [助教规则](AGENTS.md)。

## 下次从这里继续

最近在讨论 CUDA 归约和硬件调试。可先选一个现有 kernel，自己预测线程如何分组、每轮如何访问内存，再对照 PTX 和调试器观察结果。若有两份对应的 Nsight Compute 报告，再比较全局显存版与共享内存版。当前没有核实这组对照实验的实测结论。

## 已有基础

- [Assignment 01 复盘](study_notes/assignment01-retrospective.md) 记录了 CUDA、SAXPY 和 TileLang argmax 的练习经历，其中部分实现有辅助。可用一次独立复写检验掌握程度。
- [存储层次复习](study_notes/mem_hierarchy/session_2_1_review.md) 和 [带宽分析速查](study_notes/mem_hierarchy/memory_bandwidth_bound_cheatsheet.md) 涵盖算存比、带宽和 Roofline。笔记中的示例数据来自讲义。
- 12 月 9 至 12 日的讨论涉及硬件多线程、ISPC 的 uniform 与 varying、kernel 启动错误、PTX、CUDA-GDB 的十六进制 SM 掩码及 Nsight Compute 基线比较。能解释这些概念和完成实测分开记录。

## 运行条件

[Assignment 02 说明](assignment02/README.md) 按模块列出了硬件要求，题面以 [Markdown 源文件](assignment02/handout/src/assignment02.md) 为准。选择练习前先看对应模块的要求。需要 B300 的部分不能直接用 m4070 验证。尚未确认 Assignment 02 各模块的完成情况。
