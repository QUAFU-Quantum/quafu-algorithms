# QUAFU Algorithms 0.1.1

This maintenance release fixes QUBO coefficient handling, QAOA sampling statistics and validation of QUAFU job results. Public function signatures, return types and support for Python 3.9–3.13 are unchanged.

## Bug fixes

- **QUBO and QAOA.** `QUBOProblem` now reads coefficients from mappings such as `linear={0: -5}` and `quadratic={(0, 1): 2}`. Use ordered sequences for candidate bits and `feasible_initial`. QAOA computes `feasible_rate` from integer counts, so it returns exactly `1.0` when every sample is feasible.
- **VQE.** `vqe()` rejects masked initial angles before optimization or job submission, preventing hidden values from entering the circuit.
- **QUAFU jobs.** The library checks the classical readout bits and physical qubit assignments against the executed circuit when the result provides enough information. It rejects conflicting device identifiers and completed jobs that also report an error category. If the first status query fails while retrieving an existing job, the job ID remains available.

## Examples and compatibility

The Grover adaptive search, quantum kernel, VQC, QCBM and amplitude estimation scripts now print the results shown in their guides. If you parse their console output, check the new formatting. The amplitude estimation script runs a local simulation by default. Use `--replay` to recompute the historical result from recorded counts.

## 中文发行说明

本次维护更新修正了 QUBO 系数读取、QAOA 采样统计和 QUAFU 任务回执校验。公开函数签名、返回类型和 Python 3.9–3.13 支持范围保持不变。

### 问题修复

- **QUBO 与 QAOA**　`QUBOProblem` 能正确读取 `linear={0: -5}`、`quadratic={(0, 1): 2}` 等字典中的系数。候选位串和 `feasible_initial` 请使用有序序列。QAOA 直接用可行样本数除以实收总数，全部样本可行时 `feasible_rate` 精确返回 `1.0`。
- **VQE**　`vqe()` 在优化或提交任务前检查初始角度。如果数组中有被掩码标记为缺失的角度，函数会报错，避免将隐藏值用于线路。
- **QUAFU 任务**　回执信息足够时，算法包会对照实际执行的线路核对经典读出位和物理比特映射。设备标识冲突、任务已完成却同时报告错误类别时会报错。取回已有任务时，即使首次状态查询失败，也能保留任务号。

### 示例与兼容性

Grover 自适应搜索、量子核方法、VQC、QCBM 和振幅估计的脚本输出已与各自的示例说明对齐。若有程序解析这些脚本的控制台输出，请核对新格式。振幅估计脚本默认只运行本地模拟，使用 `--replay` 可根据历史计数复算实测结果。
