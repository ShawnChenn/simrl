# 在另一台服务器运行 AppWorld SimRL

在新服务器克隆训练代码。

```bash
git clone https://github.com/ShawnChenn/simrl.git
cd simrl
```

以下命令从仓库根目录执行。仓库包含训练器、worker、评分逻辑、模拟器提示词和 Controlled SimRL 的控制配置。

## 准备运行环境

1. 在目标机器准备支持 CUDA 的 verl/vLLM 训练环境和模型权重。本次实验的训练环境使用 Python 3.12、PyTorch 2.10.0、vLLM 0.19.1、Transformers 5.10.1、Ray 2.56.1 和 tensordict 0.10.0。复用已有镜像时，将这个工作树安装进对应环境。训练默认使用 SwanLab，也可以用 `LOGGER='["console"]'` 只写控制台。
2. 安装 AppWorld worker。安装脚本用 Git 和 curl 获取固定版本的 AppWorld 源码和数据。GPU 环境默认用 uv 安装依赖。设置 `VERL_USE_UV=0` 或使用非 GPU 设备时，脚本改用 Python 3.12 的 venv 和 pip，可通过 `APPWORLD_BASE_PYTHON` 指定解释器路径。它把运行时放在用户数据目录，仓库可以克隆到任意路径。如果目标机器已经有同版本的 AppWorld，可以直接设置 `APPWORLD_PYTHON` 和 `APPWORLD_DATA`，跳过安装脚本。

```bash
# 已激活与目标 GPU 匹配的训练环境
export PYBIN="$(command -v python)"
uv pip install --python "$PYBIN" --no-deps -e .

# AppWorld 单独使用 Python 3.12 和锁定的 worker 依赖
bash examples/simrl/appworld/setup.sh
```

| 配置 | 用途 |
| --- | --- |
| `MODEL_PATH` | task agent 权重目录。默认取 `verl` 同级的 `Qwen3.5-9B`。 |
| `LWM_MODEL_PATH` | 模拟器服务使用的权重目录。默认取 `verl` 同级的 `Qwen-AgentWorld-35B-A3B`。 |
| `LWM_URL` | 现成模拟器的 OpenAI 兼容端点。默认 `http://127.0.0.1:8000/v1`。 |
| `APPWORLD_RUNTIME` | worker 安装位置。默认 `${XDG_DATA_HOME:-$HOME/.local/share}/verl/appworld-42b5bcf`。包含 `.venv/bin/python` 和 `upstream/data`。多节点时各 worker 必须能访问配置的绝对路径。 |
| `DATA_DIR` | verl 的任务 parquet 目录。已有的同级 `verl-data/appworld_all` 优先，否则使用 `$APPWORLD_RUNTIME/parquet`。空目录会自动按官方划分生成。复现自定义任务子集时，请迁移原有 `train.parquet` 和 `test.parquet`。 |
| `CONTROL_PROFILE` | Controlled SimRL 的控制配置。默认使用 `examples/controlled_simrl/controls.json`。 |

## 在新机器上验证

测试启动真实的 AppWorld 评分器，模拟器响应使用固定样例和本地 HTTP stub，无需 GPU 和模型权重。

```bash
runtime=${APPWORLD_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/verl/appworld-42b5bcf}
worker=${APPWORLD_PYTHON:-$runtime/.venv/bin/python}
PYTHONPATH="$PWD/examples/simrl:$PWD/examples/simrl/appworld" "$worker" -B \
  -m unittest discover -v -s examples/simrl/realenv_rl -t examples/simrl
"$worker" -B examples/controlled_simrl/test_controlled_simrl.py -v
```

## 测试 AgentWorld 在 AppWorld 上的单步保真度

安装上面的 AppWorld worker 并启动 AgentWorld vLLM 后，从仓库根目录运行。默认连接本机 8000 端口，每次调用的思考预算为 1024 tokens。

```bash
# 快速检查，train 和 dev 各测 10 次 API 调用
bash examples/simrl/eval_appworld_fidelity.sh --limit-per-split 10 --output examples/simrl/runs/fidelity-smoke

# 完整评测，共 90 个 train 任务和 57 个 dev 任务
bash examples/simrl/eval_appworld_fidelity.sh
```

脚本从同目录的 `appworld_fidelity.bundle` 读取真实 API 调用、返回值和状态变化，使用本机 AppWorld 数据恢复任务初态。数据采用 AppWorld 官方加密格式，可随 Git 迁移。完整评测结果写入 `examples/simrl/runs/fidelity-appworld-1024/summary.json`。`dev.application_state_changing.exact_match` 衡量业务状态变化的预测准确率，`dev.response_and_state.joint.exact_match` 衡量同时评测返回值和状态的调用中两者均匹配的比例。

## 启动训练

默认使用一台 8 GPU 服务器，模拟器占 GPU 0–3，策略训练占 GPU 4–7。两个终端使用相同的环境配置。启动脚本默认向 vLLM 传入 `--reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'`。如果正在使用的 vLLM 0.19.1 服务缺少这项配置，需要用该参数重新启动服务。设置好服务后，训练端通过 `LWM_URL` 连接它。

```bash
# 终端一，激活推理环境并指定本机的模型目录
conda activate agentworld-host
CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/simrl/vllm_host_qwenAgentWorld.sh /实际路径/Qwen-AgentWorld-35B-A3B

# 终端二，设置 AgentWorld 每次模拟调用的思考预算，再选择一条训练命令
export LWM_THINKING_BUDGET=512
bash run_dapo_appworld_simrl.sh
SIMRL_REWARD_SOURCE=replay bash run_dapo_appworld_simrl.sh
bash examples/controlled_simrl/run_qwen3_5_9b_fsdp.sh
```

如果模型目录是仓库同级的 `Qwen-AgentWorld-35B-A3B`，可省略路径参数。调度器已分配好四张可见 GPU 时，可省略 `CUDA_VISIBLE_DEVICES=0,1,2,3`。host 脚本会使用当前环境中的 vLLM，并为安装在该环境中的 CUDA Toolkit 配置编译路径。

普通和 Controlled SimRL 的思考预算默认都是 512 tokens。此前的模拟器保真度实验使用 1024。每次调用的总输出上限是 8192 tokens，其中包括思考和最终回复。

普通和 Controlled SimRL 默认都用 AppWorld 官方 evaluator 对 LWM 预测的模拟终态评分。设置 `SIMRL_REWARD_SOURCE=replay` 可切换到原生动作回放，此时 Controlled 还会检查配置指定的末次工具及终态。所有 pass@1 验证均使用原生 AppWorld。

合成文件系统任务使用单独的训练入口，可从 `examples/simrl` 运行 `python -m simrl.train`。生成任务、运行训练和恢复 LoRA checkpoint 的命令见[文件系统实验说明](simrl/README.md)。Controlled 的逐轮规则和单步 GPU smoke 命令见[控制实验说明](../controlled_simrl/README.md)。
