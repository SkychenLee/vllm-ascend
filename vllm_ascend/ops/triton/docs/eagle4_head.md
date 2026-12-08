# EAGLE4 selected LM-head dot products

## Description

- **Function**: Rescore each request's candidate token IDs with the EAGLE4 draft's trained full LM head. The production caller is `vllm_ascend.worker.v2.spec_decode.eagle4.head.rescore_candidates`.
- **Formula**: `output[b, c] = float32(cast_hidden_dtype(sum_h float32(weight[indices[b, c], h]) * float32(hidden[b, h])))`.
- **Algorithm flow**: One program handles one request/candidate pair, loads its selected vocabulary row and hidden vector, reduces in FP32, and stores in the draft dtype. A subsequent conversion returns FP32 logits. The intermediate `[batch, candidates]` tensor enforces rounding: Triton-Ascend can remove an in-register FP32-to-BF16/FP16-to-FP32 cast pair. There is no `[batch, candidates, hidden]` intermediate tensor.
- **Supported modes**: Designed for Atlas A2, Atlas A3 and 950PR&950DT Products, in eager execution and ACLGraph replay. Hardware validation is tracked separately from CPU reference tests; this implementation does not support 310P.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `weight` | Input | Local full LM-head shard, `[V, H]` | FP16, BF16 or FP32 | ND; logical strides supported |
| `hidden` | Input | Draft hidden vectors, `[B, H]` | Same as `weight` | ND; logical strides supported |
| `indices` | Input | Local vocabulary row IDs, `[B, C]` | INT32 or INT64 | ND; logical strides supported |
| return value | Output | Rescored candidate logits, `[B, C]` | FP32 | Contiguous ND |

## Constraints

- All inputs are on the same NPU. `H` is positive. Each index must satisfy `0 <= index < V`; candidate selection ensures this without a device-to-host bounds check.
- The EAGLE4 Qwen3.8-27B checkpoint uses `H=5120` and `C=128`. Token IDs index the local shard before its vocabulary offset is added.
- The wrapper checks tensor ranks, matching dimensions, devices and dtypes using host metadata. It does not inspect device values or change inputs.
- Raw Triton pointer loads require ND storage. Convert the static full head once after weight loading, before warmup/capture. Logical striding is supported; opaque NZ storage is not.
- Empty batches and empty candidate sets return an empty tensor without launching a kernel.
- `HIDDEN_SIZE` and its power-of-two block size are compile-time constants. Dtypes and stride specialization classes can produce different binaries. Batch size only changes the launch grid. Candidate count is a runtime scalar with value specialization disabled.
- The regular draft model warmup calls the same wrapper before graph capture. No separate compile-only warmup owner is registered. A new dtype, hidden dimension, storage stride class, or changed compiler/cache can trigger a new compilation.

## Origin and Differences

- **Origin**: Implements selected-row dot products directly in Triton for the EAGLE4 low-rank candidate-head algorithm. The surrounding candidate selection uses PyTorch linear layers and top-k, with no dependency on `eagle_harness` or its CUDA kernels.
- **Differences**: Avoids materializing selected full-head rows on NPU. Accumulation uses FP32 and preserves the draft dtype's output rounding. TP communication and global candidate pruning are performed outside this operator.
- **Integration**: Each vocabulary shard selects its best low-rank candidates; this operator rescales them using the full head. The caller gathers candidates across TP ranks, keeps the global best `C` using these exact scores, and gives vLLM a sparse proposal represented as dense logits.

## Test Cases

CPU reference, padded-vocabulary exclusion, TP bit packing, global pruning and draft distribution tests:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tests/ut/spec_decode/test_eagle4_head.py
```

NPU accuracy and replay tests:

```bash
python -m pytest -v tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_eagle4_head.py
```

NPU tests cover the checkpoint's `H=5120`, `C=128`, multiple batch sizes, a non-power-of-two hidden dimension, strided inputs, INT32/INT64 indices, three floating-point dtypes, and empty batches. The test vocabulary has 257 rows because unused rows do not affect the kernel or its specialization.

The reference computes the selected dot products on CPU in FP64 and rounds to the draft dtype before converting to FP32. Tests apply the repository's accuracy criteria for the underlying draft dtype: at least 99% of values within the combined tolerance and the documented maximum absolute error. The graph replay test changes hidden values between replays to detect stale captured inputs. End-to-end GSM8K latency, throughput, acceptance and accuracy must be measured with the full checkpoint; CPU tests do not establish those results.
