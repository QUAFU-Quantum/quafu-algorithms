# QUAFU 算法接口索引

[English](algorithms_en.md) · **简体中文**

本页对应当前目录中的源码。按[安装与快速开始](getting-started.md)配置环境。下表的函数和模型都从 `quafu_algorithms` 导入。点击算法名查看完整示例及预期输出，点击函数名查看对应的 Python 源码。

## 选择算法

| 任务与示例 | 接口和输入 | 读取结果 | 云端运行时的测量 |
| --- | --- | --- | --- |
| [VQE](../examples/vqe/page-handoff.md) 求基态能量 | [vqe](../src/quafu_algorithms/algorithms/vqe.py) 接收 Pauli 系数表和试探线路，最右字符对应 q0 | `energy` 与系数同单位，`theta` 为弧度 | 只支持 Baihua 定参，设 `max_rounds=0`，有参数时传 `initial`。每组可共同测量的项一条线路，纯常数无需提交 |
| [QAOA](../examples/qaoa/page-handoff.md) 最小化二元目标 | [qaoa](../src/quafu_algorithms/algorithms/qaoa.py) 接收 `QUBOProblem`，角度先排全部 γ 再排全部 β | 读取均值 `value`、`cvar` 和可行率 `feasible_rate`。未采到可行解时，最佳可行样本 `best_solution` 和对应的目标值 `best_value` 均为 `None` | 定参传 `initial` 并设 `max_rounds=0`，一条线路。均值和 CVaR 使用全部实收计数 |
| [量子随机数与公平抽取](../examples/qrng/page-handoff.md) | [qrng](../src/quafu_algorithms/algorithms/qrng.py) 传位数和采样次数 | `counts` 为直方图，`shots` 为实收次数，`ones[0]` 为实收结果中最右位是 1 的比例 | 一条线路。输入既有计数时见下文 |
| [Grover 自适应搜索](../examples/grover_adaptive/page-handoff.md) | [grover_adaptive_search](../src/quafu_algorithms/algorithms/grover_adaptive.py) 传长度为 2 的正整数次幂的得分表，分数越低越好 | `index`、`score`、`rounds`。显式给门槛且未抽到改进时，前两项为 `None` | 每个测量轮次单独提交。自适应模式无更优候选时提前结束。同时指定 `iterations` 和 `max_rounds` 可做固定迭代诊断 |
| [量子核方法](../examples/quantum_kernel/page-handoff.md) 计算样本相似度 | [fidelity_kernel](../src/quafu_algorithms/algorithms/quantum_kernel.py) 两组二维特征，形状为 `(n, 2)`、`(m, 2)` | `kernel_matrix` 形状为 `(n, m)`，`measured_pairs` 列出采样位置 | 每个需测的样本对一条线路。相同样本直接填 1，自核矩阵对称项复用 |
| [最大似然振幅估计](../examples/amplitude_estimation/page-handoff.md) | [amplitude_estimation](../src/quafu_algorithms/algorithms/amplitude_estimation.py) 传态制备线路、目标位及有序的幂次，正幂还需相应放大线路 | `amplitude` 为目标位读到 1 的估计概率，`hits` 和 `shots` 按输入顺序逐组返回 | 每个幂次一条线路。已有计数可离线拟合 |
| [变分量子分类器](../examples/vqc/page-handoff.md) | [vqc](../src/quafu_algorithms/algorithms/vqc.py) 用 `mode="train"` 输入标注样本，`mode="predict"` 输入单个样本和模型 | 训练读 `model`，预测读 `probability` 和 `label`。达到模型阈值即为类别 1 | 本地训练，云端预测一条线路。重建模型时保留训练阈值 |
| [量子线路玻恩机](../examples/qcbm/page-handoff.md) | [qcbm](../src/quafu_algorithms/algorithms/qcbm.py) 用 `mode="train"` 拟合按位串排列的概率，`mode="sample"` 传入模型 | 训练读 `model`，采样读 `counts`、`frequencies`、`tvd` | 本地训练，云端采样一条线路。`max_rounds` 用于训练，`shots`、`seed`、`timeout` 留给采样 |
| [Deutsch](../examples/deutsch/page-handoff.md) 区分常量和平衡函数 | [deutsch](../src/quafu_algorithms/algorithms/deutsch.py) 传 `f(0)` 和 `f(1)`，或传两比特可逆查询线路 | `classification` 为 `constant`、`balanced` 或平票时的 `inconclusive` | 一条线路，按实收计数多数判定 |

## 本地、云端和已有记录

- 默认 `backend="simulator"` 在本地计算。有限采样的随机种子影响本地采样。VQE 本地直接计算期望，量子核和 VQC 预测在 `shots=None` 时返回精确模拟值。
- 使用 `[quafu]` 安装并运行 `quafu login` 后，可选算法支持的固定后端。`backend="sim"` 是云端模拟，`backend="Baihua"` 是真机。两者在需要测量时都会提交新任务。设备名与权限以账号实际可用范围为准。各线路分别请求 `shots` 次，统计以实际返回的次数为准。
- 只有 `qrng(n_qubits=..., backend="replay", counts=...)` 接受直方图回放。直方图不保留比特先后顺序。`toeplitz_extract(bits, output_bits, seed_bits)` 要求有序输入。公平抽取先用 `commit_draw()` 固定名单、人数、计数和抽取编号，在独立种子公开前公布承诺，再用 `fair_draw()` 验证并抽取，结果在 `selected`。
- `estimate_amplitude(powers, hits, shots)` 在本地按相同位置配对幂次、命中数和实收次数，返回概率。三列都应有序，不能用集合或字典代替。查看[五项 Baihua 历史复算](../examples/first-batch-baihua-public-records.md)。

## 输入和线路检查

- VQE 和 QAOA 的初始角度、QAOA 的热启动概率、Grover 的得分表和量子核的样本特征都需要完整数据。使用 NumPy 掩码数组时，请先补齐缺失值或重新选择样本。
- `QUBOProblem` 的线性系数可以按变量顺序写成 `linear=[-5, 0]`，也可用带索引的 `linear=[(0, -5)]` 或 `linear={0: -5}`。这三种写法在两个变量时都表示第一项系数为 −5、第二项为 0。二次项可用 `quadratic=[(0, 1, 2)]` 或 `quadratic={(0, 1): 2}`。初始位串和候选解按变量顺序传入。
- 向 VQE、Deutsch 或振幅估计传入自定义线路时，云端执行需要将线路转换为 OpenQASM 2。对于矩阵与门定义可能不一致的操作（例如含不对易项的 `PauliEvolutionGate`），算法包会核对矩阵，必要时重新分解。独立矩阵核验限单个门最多 4 个量子比特，整条线路可以更宽。若门超出核验范围、既无可用矩阵也无门定义，或分解无法保持等价，提交前会抛出 `ValueError`。可先将该门分解成已确认的基础门，再用同一条分解后的线路做本地和云端计算。
- 振幅估计的 `confidence_level` 转为浮点数后必须严格介于 0 和 1 之间。云端测量完成后若拟合失败，可从异常中取回任务号和测量记录。

## 超时和异常

`timeout` 以秒计。等待超时后任务可能仍在执行。保存 SDK 超时异常的 `job_id`，可用 `quafu.job(job_id).results(timeout=180)` 重新读取。常规云端结果的 `record["job_id"]` 标识任务组，Grover 各组记录在 `record["rounds"]`。

已提交任务遇到异常回执时，查看 `AlgorithmExecutionError.job_id` 和 `record`。VQE 的 `VQEExecutionError` 是它的子类。如果 SDK 在返回整组结果前解码失败，记录中可能只有任务组号。Grover 后续轮次失败时还可查看 `completed_records` 和 `completed_rounds`。

算法包会核对回执中的设备名、经典位、物理比特编号、最终布局与可解析的执行测量指令。执行线路多测或漏测经典位、读出位置相互矛盾，或指定芯片的模拟后端与回执中的芯片名冲突时，算法包会拒绝使用该回执。旧回执可能缺少部分字段，不能仅凭计数推断物理比特编号。
