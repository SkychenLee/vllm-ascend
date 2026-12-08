# Qwen3.8-27B EAGLE4 单链推测解码

## Introduction

[EAGLE-Corp/Qwen3.8-27B-EAGLE4](https://huggingface.co/EAGLE-Corp/Qwen3.8-27B-EAGLE4)
是 Qwen3.8-27B 的草稿模型，需要与对应主模型一起使用。
通过 `--speculative-config` 中的 `method="eagle4"` 启用固定长度单链，
`num_speculative_tokens` 表示每轮提出的草稿 token 数，不含主模型补充的 token。

本实现使用 vLLM 的自定义 speculator 注册接口，复用 EAGLE 的单链执行与标准拒绝采样。
无需安装 `eagle-harness` 或应用参考 PR 的树解码补丁。

## Supported Features

| 项目 | 范围 |
| --- | --- |
| 草稿策略 | 固定长度、自回归单链 |
| 候选头 | 低秩候选选择、完整草稿头精确重算、TP 合并后全局 top-k |
| 权重 | 未量化的 BF16 / FP16 草稿与候选头 |
| 并行 | 主模型和草稿使用相同 TP；不支持 PP、DP、CP、DBO |
| 主模型输入 | 文本；多模态主模型需指定 `--language-model-only` |
| 验证 | `rejection_sample_method="standard"` |
| 不在当前范围内 | 树解码、自适应验证、动态草稿长度、LoRA、PD 分离、量化 KV |

## Environment Preparation

使用包含自定义 speculator 配置接口的 vLLM 和对应 vLLM Ascend main。
安装与该 main 对齐的 PyTorch、torch-npu、CANN 和 Triton Ascend，参照
[源码安装指南](../../getting_started/installation.md)。模型文件可以使用 Hugging Face ID 或本地完整路径。
Qwen3.8-27B 主模型的部署要求见 [主模型教程](Qwen3.8-27B.md)。

## Deployment

以下为 TP2 配置。`ASCEND_RT_VISIBLE_DEVICES` 使用逻辑设备编号，启动前确认所选设备可用。

```bash
ASCEND_RT_VISIBLE_DEVICES=2,3 vllm serve Qwen/Qwen3.8-27B \
  --host 127.0.0.1 --port 8000 --served-model-name qwen38-eagle4 \
  --tensor-parallel-size 2 --dtype bfloat16 --language-model-only \
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.85 \
  --no-enable-prefix-caching --no-async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32]}' \
  --speculative-config '{"method":"eagle4","model":"EAGLE-Corp/Qwen3.8-27B-EAGLE4","num_speculative_tokens":7}'
```

定位图模式问题时，可以用 `--enforce-eager` 替换上述 `--compilation-config`。
主模型配置的理论上下文长度不等同于此示例经过资源规划的 `8192`；更长上下文需独立验证。

## Functional Verification

```bash
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-eagle4","messages":[{"role":"user","content":"12乘以7是多少？"}],"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

除成功返回文本外，还应检查 `/metrics` 中的 `vllm:spec_decode_num_draft_tokens_total`
和 `vllm:spec_decode_num_accepted_tokens_total` 确实增加。仅成功启动不能证明草稿权重和推测路径正确。
两卡回归测试位于 `tests/e2e/pull_request/two_card/model_runner_v2/test_eagle4.py`。

## Accuracy Evaluation

GSM8K 对比使用同一 Qwen3.8-27B BF16 主模型、同一测试题顺序、8-shot 提示词、
`temperature=0`、关闭 thinking、相同输出上限。保留逐题答案，分别报告正确率、失败率和截断率。
验证长提示词时，应包含超过草稿滑动窗口 `4096` token 的输入。

官方准确率另用 lm-eval 0.4.12 的 `gsm8k`，官方随机 8-shot、多轮 chat、seed 1234，
非 thinking、并发 8、输出上限 1024 token；完整 1319 题实测如下。

| 官方过滤器 | exact_match | 正确 / 1319 | 标准误 |
| --- | ---: | ---: | ---: |
| strict-match | 0.9704321455648218 | 1280 | 0.004665893134220767 |
| flexible-extract | 0.9711902956785443 | 1281 | 0.004607484283767468 |

其中 4 题达到输出上限，全部保留在分母中，无 HTTP 错误或抢占，草稿实际提出并接受 token。
该结果来自 `local-chat-completions` API 后端，已写入
`tests/e2e/models/configs/Qwen3.8-27B-EAGLE4.yaml` 作为回归参考。
仓库内进程 `vllm` 评测后端尚未完整运行，不能把 API 实测称为该 pytest 已通过。
下文性能测试使用固定的 8 条示例与不同输出上限，其准确率与此官方协议分别报告。

## Performance

对比无推测基线、EAGLE4、主模型原生 MTP 和
[Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)。
固定草稿长度为 K7；DFlash2 checkpoint 的 `block_size=8` 对应 7 个草稿 token。
各方法的草稿层数、候选头与缓存占用不同，K7 不代表相同计算或内存预算。

预热不计入测量。记录总输出吞吐、TTFT、TPOT、接受率及每轮推进 token 数，
所有加速比使用同设备、相同 TP、图模式、并发、输入与采样参数下的无推测基线。
算子微基准或其他硬件上的模型卡数据不能替代 Ascend 的 GSM8K 实测。

### Ascend 实测

以下结果基于 vLLM Ascend main `c0c640785` 加本次适配，vLLM main `c45b65968`，
Ascend910_9362、TP2、BF16、CANN 9.2.1、torch-npu 2.13.0.post1、Transformers 5.19.0。
服务使用上面的图模式及资源配置，服务和请求 seed 均为 42。
输入是 GSM8K test 的全部 1319 题，每题固定 train 前 8 条示例；非 thinking、temperature 0、
输出上限 4096 token。全量并发 8 测一次；并发 1/32 使用固定 64 题各测三次，
表中后两者为输出吞吐中位数。预热排除在外，失败和截断保留在准确率分母中。

| 方法 | C1 tokens/s | 全量 C8 tokens/s | C32 tokens/s | 全量正确数 / 1319 |
| --- | ---: | ---: | ---: | ---: |
| 无推测基线 | 30.52 | 173.00 | 188.88 | 1280 |
| EAGLE4 K7 | 111.69 | 378.17 | 331.37 | 1280 |
| MTP K7 | 102.83 | 365.70 | 333.51 | 1282 |
| DFlash2 K7 | 120.85 | 394.20 | 408.36 | 1281 |

全量四组各有 1 题达到输出上限，其速率为相同 token 上限下的观测值，不能称为完整答案加速比。
样本各轮没有失败、截断或抢占；C32 三轮吞吐的样本标准差依次为 9.49、18.49、44.03、51.25 tokens/s。
三轮实际生成文本及长度会变化，64 题的小样本也不代表稳定饱和吞吐。
EAGLE4 的 C32 TTFT p50 为 8.121 秒，基线为 0.652 秒；TPOT p50 为 27.91 ms，
基线为 83.73 ms。吞吐与解码改善伴随首字延迟代价。

单独测试 EAGLE4 K3 后，C1/C32 中位吞吐较 K7 下降 22.16%/12.01%，
C32 TTFT p50 降为 5.466 秒，但出现 10 次抢占，因而示例保留 K7。
此调参没有测全量 1319 题，不提供 K3 全量准确率。

相同全量总分不代表逐题或逐 token 一致：EAGLE4 与基线有双向各 3 题正确性翻转，
原文完全一致为 919/1319。已有开放长提示的逐 token 验收未全部通过，且基线自身也观察到
跨批次输出变化；原因尚未排除。后续明确预期的长数字复制验收通过，不消除此前失败。
因此本结果不证明一般生成的逐位等价。当前实测范围为 BF16、TP2、文本输入、8192 上下文；
FP16 候选头算子通过验证，完整 FP16 模型、视觉请求和 128K 上下文未实测。
