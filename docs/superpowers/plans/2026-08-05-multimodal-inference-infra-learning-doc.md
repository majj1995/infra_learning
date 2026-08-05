# Multimodal Inference Infra Learning Guide Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a systematic Chinese learning guide, executable labs, visual explanations, and troubleshooting references for Qwen-VL inference from native model execution through vLLM and vLLM-Ascend on NVIDIA GPU and Ascend 910B/910C.

**Architecture:** The guide follows one canonical image-text request through six decoupled layers: native model structure, engine-free generation, problems exposed by the baseline, complete vLLM architecture, GPU/NPU backends, and performance diagnosis. A machine-readable chapter manifest and a standard-library validator enforce chapter structure, primary-source citations, code/lab links, and required Mermaid/SVG visual coverage.

**Tech Stack:** Markdown, Mermaid, SVG, Python 3.11+, pytest, PyTorch, Transformers, vLLM, vLLM-Ascend, torch_npu, CANN profiling tools, NVIDIA Nsight tools.

## Global Constraints

- `sources/` is read-only; do not edit, move, rename, or delete it.
- Core scope is image-text understanding with the Qwen-VL family; audio, diffusion generation, and full video inference are out of scope for the first delivery.
- “Without an inference engine” means PyTorch/Transformers may load and execute the model, but vLLM, SGLang, and TensorRT-LLM are not used.
- Native model structure must be explained independently of serving frameworks.
- vLLM mechanisms must be derived from observable limitations of the naïve baseline, then taught again as one coherent system.
- NVIDIA experiments use GPU/CUDA; production mapping targets Ascend 910B/910C with vLLM-Ascend, torch_npu, and CANN.
- Every core principle requires at least one structural, computational, or data-flow figure.
- Every cross-component or cross-function code path requires at least one call-chain or sequence figure.
- Figures must agree with formulas, tensor shapes, source identifiers, and applicable versions.
- Version-sensitive claims must cite current official source code, model cards, release notes, papers, or vendor documentation.
- Hardware results must be labeled `Verified`, `Syntax/Logic Checked`, or `Hardware Required`; do not invent GPU/NPU measurements.
- Markdown is the primary artifact format; diagrams must use versionable Mermaid or SVG sources.
- Each task ends with tests or document-contract validation and an independently reviewable commit.

---

## File Map

```text
multimodal-inference-infra/
├── README.md
├── pyproject.toml
├── textbook/
│   ├── 01-foundations/
│   ├── 02-qwen-vl-native-model/
│   ├── 03-native-generation/
│   ├── 04-from-problems-to-vllm/
│   ├── 05-vllm-architecture/
│   ├── 06-gpu-and-ascend-backends/
│   └── 07-performance-and-troubleshooting/
├── labs/
│   ├── common/
│   ├── model_trace/
│   ├── native_generation/
│   ├── scheduling_simulator/
│   ├── backend_probe/
│   └── benchmark/
├── cases/
├── reference/
│   ├── chapter-manifest.json
│   ├── content-contract.md
│   ├── source-registry.md
│   ├── version-baseline.md
│   ├── glossary.md
│   ├── formulas.md
│   ├── tensor-shapes.md
│   ├── metrics.md
│   ├── tool-map.md
│   └── compatibility-matrix.md
├── assets/
│   ├── samples/canonical-vlm-scene.svg
│   └── diagrams/
├── tools/check_docs.py
└── tests/
```

Each textbook Markdown file owns one concept boundary. Inline Mermaid is the default rendered figure format; reusable or high-detail figures also keep source under `assets/diagrams/`.

### Task 1: Scaffold the Guide and Enforce the Documentation Contract

**Files:**
- Create: `multimodal-inference-infra/README.md`
- Create: `multimodal-inference-infra/pyproject.toml`
- Create: `multimodal-inference-infra/reference/content-contract.md`
- Create: `multimodal-inference-infra/reference/chapter-manifest.json`
- Create: `multimodal-inference-infra/reference/source-registry.md`
- Create: `multimodal-inference-infra/reference/version-baseline.md`
- Create: `multimodal-inference-infra/tools/check_docs.py`
- Create: `multimodal-inference-infra/tests/test_check_docs.py`

**Interfaces:**
- Produces: `validate_repository(root: pathlib.Path) -> list[str]`
- Produces: manifest entries with `path`, `required_headings`, `min_mermaid`, `required_links`, and `status`.
- Consumes: no earlier task output.

- [ ] **Step 1: Write failing contract tests**

```python
from pathlib import Path
from tools.check_docs import validate_repository


def test_missing_required_figure_is_reported(tmp_path: Path):
    (tmp_path / "chapter.md").write_text("# Title\n\n## Input\n", encoding="utf-8")
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference/chapter-manifest.json").write_text(
        '[{"path":"chapter.md","required_headings":["Input"],'
        '"min_mermaid":1,"required_links":[],"status":"Syntax/Logic Checked"}]',
        encoding="utf-8",
    )
    assert validate_repository(tmp_path) == ["chapter.md: expected at least 1 Mermaid figure, found 0"]
```

- [ ] **Step 2: Run the focused test and confirm the import or assertion fails**

Run: `cd multimodal-inference-infra && python -m pytest tests/test_check_docs.py -v`  
Expected: FAIL because `tools.check_docs` does not exist.

- [ ] **Step 3: Implement the manifest validator**

```python
def validate_repository(root: Path) -> list[str]:
    manifest_path = root / "reference/chapter-manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for entry in entries:
        path = root / entry["path"]
        if not path.exists():
            errors.append(f'{entry["path"]}: file is missing')
            continue
        text = path.read_text(encoding="utf-8")
        for heading in entry["required_headings"]:
            if not re.search(rf"^#+\s+{re.escape(heading)}\s*$", text, re.MULTILINE):
                errors.append(f'{entry["path"]}: missing heading {heading!r}')
        count = text.count("```mermaid")
        if count < entry["min_mermaid"]:
            errors.append(
                f'{entry["path"]}: expected at least {entry["min_mermaid"]} '
                f'Mermaid figure, found {count}'
            )
        for linked_path in entry["required_links"]:
            if linked_path not in text:
                errors.append(f'{entry["path"]}: missing required link {linked_path!r}')
    return errors
```

Add a CLI that prints each error and exits `1`, otherwise prints the number of validated chapters and exits `0`.

- [ ] **Step 4: Create the content contract and complete chapter manifest**

The contract must require these headings for principle chapters: `学习目标`, `为什么存在`, `输入`, `计算过程`, `输出`, `图解`, `源码入口`, `实验`, `常见误区`, `参考资料`. Code-flow chapters replace the middle headings with `调用入口`, `关键对象`, `执行时序`, `状态变化`, and `输出与观测`.

The manifest must list every planned textbook chapter, a nonzero `min_mermaid`, its lab/reference links, and one of the three allowed validation states.

- [ ] **Step 5: Add the root learning map and version/source templates**

`README.md` must show the seven-part dependency path, two reading routes (sequential learning and incident lookup), the fixed validation-state legend, and links to every part. `source-registry.md` records claim, official URL, repository tag/commit, access date, and used chapter. `version-baseline.md` records model revision, framework, driver/runtime, hardware, and validation status without fabricating values.

- [ ] **Step 6: Run the tests and validator**

Run: `cd multimodal-inference-infra && python -m pytest tests/test_check_docs.py -v`  
Expected: PASS.  
Run: `cd multimodal-inference-infra && python tools/check_docs.py`  
Expected: FAIL only for manifest-listed chapters not yet created; save that expected list as the build backlog.

- [ ] **Step 7: Commit**

```bash
git add multimodal-inference-infra
git commit -m "docs: scaffold inference infra learning guide"
```

### Task 2: Create the Canonical Request and Pure Shape/Memory Calculators

**Files:**
- Create: `multimodal-inference-infra/assets/samples/canonical-vlm-scene.svg`
- Create: `multimodal-inference-infra/labs/common/canonical_request.py`
- Create: `multimodal-inference-infra/labs/common/shape_math.py`
- Create: `multimodal-inference-infra/tests/test_shape_math.py`
- Create: `multimodal-inference-infra/reference/tensor-shapes.md`

**Interfaces:**
- Produces: `CanonicalRequest(image_path: Path, prompt: str, seed: int, max_new_tokens: int)`.
- Produces: `load_canonical_request(root: Path) -> CanonicalRequest`.
- Produces: `merged_visual_tokens(grid_t: int, grid_h: int, grid_w: int, spatial_merge_size: int) -> int`.
- Produces: `kv_cache_bytes(num_layers: int, num_kv_heads: int, head_dim: int, sequence_length: int, bytes_per_element: int, batch_size: int = 1) -> int`.

- [ ] **Step 1: Write failing shape and memory tests**

```python
def test_merged_visual_token_count():
    assert merged_visual_tokens(1, 32, 48, 2) == 384


def test_kv_cache_counts_keys_and_values():
    assert kv_cache_bytes(2, 4, 8, 16, 2, batch_size=1) == 4096
```

- [ ] **Step 2: Run tests and verify failure**

Run: `cd multimodal-inference-infra && python -m pytest tests/test_shape_math.py -v`  
Expected: FAIL because the helpers are undefined.

- [ ] **Step 3: Implement validated pure functions**

Reject nonpositive dimensions with `ValueError`. Reject `grid_h` or `grid_w` not divisible by `spatial_merge_size`. Calculate KV bytes as `batch × layers × 2(K,V) × kv_heads × sequence × head_dim × bytes_per_element`.

- [ ] **Step 4: Create the canonical SVG and request definition**

The SVG must contain countable geometric objects, colors, a short printed label, and fixed `width`, `height`, and `viewBox`. The prompt must ask for a deterministic description that exercises both visual recognition and text reading. Use seed `7`, Greedy decoding, and `max_new_tokens=32`.

- [ ] **Step 5: Document the generic formulas without claiming a Qwen-version-specific processor result**

Explain the pure formulas, then state that the actual processor output grid must be read from the selected model revision and recorded by Task 4. Include a Mermaid tensor-flow figure from image dimensions to merged visual tokens.

- [ ] **Step 6: Run tests and commit**

Run: `cd multimodal-inference-infra && python -m pytest tests/test_shape_math.py -v`  
Expected: PASS.

```bash
git add multimodal-inference-infra
git commit -m "feat: add canonical VLM request and shape calculators"
```

### Task 3: Write the Foundations and Measurement Model

**Files:**
- Create: `multimodal-inference-infra/textbook/01-foundations/01-system-layers.md`
- Create: `multimodal-inference-infra/textbook/01-foundations/02-request-and-token-model.md`
- Create: `multimodal-inference-infra/textbook/01-foundations/03-prefill-and-decode.md`
- Create: `multimodal-inference-infra/textbook/01-foundations/04-performance-metrics.md`
- Create: `multimodal-inference-infra/reference/glossary.md`
- Create: `multimodal-inference-infra/reference/formulas.md`
- Create: `multimodal-inference-infra/reference/metrics.md`
- Modify: `multimodal-inference-infra/reference/chapter-manifest.json`

**Interfaces:**
- Consumes: content contract and validator from Task 1.
- Produces: stable vocabulary and formulas used by all later chapters.

- [ ] **Step 1: Write the four chapters to the contract**

Explain the model/engine/backend/hardware boundary; request, sequence, text token, visual token, batch, and cache block; Prefill versus Decode; and TTFT, TPOT, ITL, throughput, concurrency, utilization, and goodput. Each definition must include unit, measurement boundary, common aggregation error, and the layer that can influence it.

- [ ] **Step 2: Add required visual explanations**

Include at minimum: one four-layer architecture diagram, one request-to-token data-flow diagram, one Prefill/Decode timeline, and one metric measurement timeline. Each diagram must have a numbered caption and a paragraph that walks the reader through its reading order.

- [ ] **Step 3: Add worked numerical examples**

Use one request with explicit input token, visual token, output token, TTFT, and per-token timestamp values. Calculate TPOT, end-to-end latency, output throughput, and KV-cache memory using the Task 2 helpers and show units at every step.

- [ ] **Step 4: Validate and commit**

Run: `cd multimodal-inference-infra && python tools/check_docs.py`  
Expected: no errors for `textbook/01-foundations/*`; later chapters may remain listed as missing.  
Run: `cd multimodal-inference-infra && python -m pytest -v`  
Expected: PASS.

```bash
git add multimodal-inference-infra
git commit -m "docs: explain multimodal inference foundations"
```

### Task 4: Document and Trace the Native Qwen-VL Model

**Files:**
- Create: `multimodal-inference-infra/textbook/02-qwen-vl-native-model/01-input-processor.md`
- Create: `multimodal-inference-infra/textbook/02-qwen-vl-native-model/02-vision-encoder.md`
- Create: `multimodal-inference-infra/textbook/02-qwen-vl-native-model/03-modality-fusion-and-mrope.md`
- Create: `multimodal-inference-infra/textbook/02-qwen-vl-native-model/04-language-decoder.md`
- Create: `multimodal-inference-infra/textbook/02-qwen-vl-native-model/05-end-to-end-tensor-trace.md`
- Create: `multimodal-inference-infra/textbook/02-qwen-vl-native-model/06-qwen-version-evolution.md`
- Create: `multimodal-inference-infra/labs/model_trace/snapshot.py`
- Create: `multimodal-inference-infra/labs/model_trace/trace_qwen_vl.py`
- Create: `multimodal-inference-infra/tests/test_snapshot.py`
- Modify: `multimodal-inference-infra/reference/source-registry.md`
- Modify: `multimodal-inference-infra/reference/tensor-shapes.md`

**Interfaces:**
- Produces: `TensorSnapshot(name: str, shape: tuple[int, ...], dtype: str, device: str, minimum: float | None, maximum: float | None, mean: float | None, sample: list[float])`.
- Produces: `make_snapshot(name: str, tensor: object, max_values: int = 8) -> TensorSnapshot`.
- Produces: CLI `python -m labs.model_trace.trace_qwen_vl --model MODEL --image PATH --prompt TEXT --output trace.json`.

- [ ] **Step 1: Pin official evidence before describing versions**

Use only official Qwen model repositories/model cards, Transformers source, Qwen technical reports, and official release notes. Record the exact model revision, Transformers version or commit, access date, and claim-to-source mapping. If a named Qwen3.5/3.6 artifact is not publicly verifiable, document that evidence boundary instead of inferring its structure from another version.

- [ ] **Step 2: Write failing snapshot tests**

Test stable JSON output, shape conversion to integer tuples, `max_values` truncation, and safe handling of tensors for which min/max/mean are disabled. Use a tiny CPU tensor so tests do not require model weights or accelerator hardware.

- [ ] **Step 3: Implement the snapshot helper and trace CLI**

The trace CLI must record processor outputs, vision grid metadata, merged vision features, fused input sequence, selected decoder-layer inputs/outputs, final logits, selected next token, software versions, and validation state. Hooks must be registered by explicit module name and always removed in `finally`.

- [ ] **Step 4: Write the model chapters using one uniform component template**

For every component answer: why it exists, exact inputs, shape derivation, operation sequence, formula, parameter/compute implications, outputs, next consumer, source location, and observable intermediate values. Keep native model behavior separate from vLLM behavior.

- [ ] **Step 5: Create the visual set**

Required figures: processor data flow; patch/grid/merge example with concrete dimensions; one vision block; MRoPE axes and position IDs; modality insertion sequence; one decoder layer; Attention Q/K/V shapes; end-to-end tensor Sankey-style flow; and a version-evolution matrix. Code-flow diagrams must name the official classes/functions for the pinned revision.

- [ ] **Step 6: Verify local logic and mark hardware execution honestly**

Run: `cd multimodal-inference-infra && python -m pytest tests/test_snapshot.py tests/test_shape_math.py -v`  
Expected: PASS.  
Run the trace CLI only if compatible local weights exist. Otherwise check `--help`, import safety, JSON schema logic, and label the actual model run `Hardware Required`.

- [ ] **Step 7: Validate and commit**

Run: `cd multimodal-inference-infra && python tools/check_docs.py` and confirm no Part 2 figure/source/heading errors.

```bash
git add multimodal-inference-infra
git commit -m "docs: explain and trace native Qwen VL execution"
```

### Task 5: Build the Engine-Free Generation Labs

**Files:**
- Create: `multimodal-inference-infra/textbook/03-native-generation/01-forward-vs-generation.md`
- Create: `multimodal-inference-infra/textbook/03-native-generation/02-naive-autoregressive-loop.md`
- Create: `multimodal-inference-infra/textbook/03-native-generation/03-sampling.md`
- Create: `multimodal-inference-infra/textbook/03-native-generation/04-kv-cache.md`
- Create: `multimodal-inference-infra/textbook/03-native-generation/05-prefill-decode-and-batching.md`
- Create: `multimodal-inference-infra/labs/native_generation/sampling.py`
- Create: `multimodal-inference-infra/labs/native_generation/generate.py`
- Create: `multimodal-inference-infra/tests/test_sampling.py`
- Create: `multimodal-inference-infra/tests/test_generation.py`

**Interfaces:**
- Produces: `greedy_token(logits: torch.Tensor) -> torch.Tensor`.
- Produces: `sample_token(logits: torch.Tensor, temperature: float, top_k: int | None, top_p: float | None, generator: torch.Generator) -> torch.Tensor`.
- Produces: `GenerationStep(token_id: int, position: int, logits_shape: tuple[int, ...], cache_length: int, elapsed_ms: float)`.
- Produces: `generate_naive(model, input_ids, attention_mask, max_new_tokens, eos_token_id) -> tuple[torch.Tensor, list[GenerationStep]]`.
- Produces: `generate_cached(model, input_ids, attention_mask, max_new_tokens, eos_token_id) -> tuple[torch.Tensor, list[GenerationStep]]`.

- [ ] **Step 1: Write deterministic sampling tests**

Test Greedy selection, temperature validation, Top-k masking, Top-p cumulative masking, fixed-generator reproducibility, and batch shape preservation.

- [ ] **Step 2: Implement the smallest sampling functions and pass tests**

Run: `cd multimodal-inference-infra && python -m pytest tests/test_sampling.py -v`  
Expected: PASS with CPU tensors.

- [ ] **Step 3: Write generation tests with a deterministic fake causal model**

The fake model must return a known next-token sequence and a cache object whose sequence length increases by one per Decode step. Assert that the naïve path sends the full sequence each step, the cached path sends only the new token after Prefill, EOS stops both paths, and both produce identical token IDs.

- [ ] **Step 4: Implement naïve and cached loops**

Make every update explicit: model input, logits selection, sampling, token append, attention-mask append, position/cache update, stop check, and step recording. Do not call `model.generate()`.

- [ ] **Step 5: Write chapters and visual code walkthroughs**

Include a line-by-line flow diagram of each loop, an expanding-sequence diagram for full recomputation, a KV-cache memory layout, Prefill/Decode sequence diagrams, and static-batch padding waste. Link each diagram node to the relevant lab function.

- [ ] **Step 6: Run tests, validation, and commit**

Run: `cd multimodal-inference-infra && python -m pytest tests/test_sampling.py tests/test_generation.py -v`  
Expected: PASS.  
Run: `cd multimodal-inference-infra && python tools/check_docs.py` and confirm no Part 3 errors.

```bash
git add multimodal-inference-infra
git commit -m "feat: add engine-free autoregressive generation labs"
```

### Task 6: Derive vLLM from Measurable Baseline Problems

**Files:**
- Create: `multimodal-inference-infra/textbook/04-from-problems-to-vllm/01-serving-requirements.md`
- Create: `multimodal-inference-infra/textbook/04-from-problems-to-vllm/02-static-to-continuous-batching.md`
- Create: `multimodal-inference-infra/textbook/04-from-problems-to-vllm/03-from-contiguous-to-paged-kv.md`
- Create: `multimodal-inference-infra/textbook/04-from-problems-to-vllm/04-prefill-scheduling-and-prefix-reuse.md`
- Create: `multimodal-inference-infra/textbook/04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md`
- Create: `multimodal-inference-infra/labs/scheduling_simulator/simulator.py`
- Create: `multimodal-inference-infra/tests/test_scheduler_simulator.py`

**Interfaces:**
- Produces: `RequestSpec(request_id: str, arrival_step: int, prompt_tokens: int, output_tokens: int)`.
- Produces: `TimelineEvent(step: int, request_id: str, phase: str, scheduled_tokens: int)`.
- Produces: `simulate_static_batch(requests: list[RequestSpec], token_budget: int) -> list[TimelineEvent]`.
- Produces: `simulate_continuous_batch(requests: list[RequestSpec], token_budget: int) -> list[TimelineEvent]`.

- [ ] **Step 1: Test scheduling invariants**

Assert that no step exceeds the token budget, arrivals are not scheduled early, completed requests disappear, short requests can join a continuous batch without waiting for an earlier long request to finish, and both simulators execute the requested token totals.

- [ ] **Step 2: Implement the pure scheduling simulator and timeline export**

Export JSON events that diagrams and experiments can consume. Keep the simulator educational: document that it illustrates scheduling pressure and does not claim to reproduce a particular vLLM release.

- [ ] **Step 3: Write one problem-to-mechanism case per chapter**

Each case must contain baseline code path, workload, observed metric, root cause, vLLM design objective, data structure, algorithm, trade-off, failure boundary, GPU/NPU consideration, and one comparison experiment.

- [ ] **Step 4: Add problem-first visuals**

Required: static versus continuous batching timeline; contiguous versus paged KV layout; Prefill blocking Decode timeline; Chunked Prefill budget timeline; Prefix Cache hit/miss tree; multimodal Encoder reuse; and multi-card communication boundary.

- [ ] **Step 5: Verify and commit**

Run: `cd multimodal-inference-infra && python -m pytest tests/test_scheduler_simulator.py -v`  
Expected: PASS.  
Run: `cd multimodal-inference-infra && python tools/check_docs.py` and confirm no Part 4 errors.

```bash
git add multimodal-inference-infra
git commit -m "docs: derive vLLM from baseline serving problems"
```

### Task 7: Write the Complete, Versioned vLLM Architecture Guide

**Files:**
- Create: `multimodal-inference-infra/textbook/05-vllm-architecture/01-processes-and-components.md`
- Create: `multimodal-inference-infra/textbook/05-vllm-architecture/02-request-lifecycle-and-scheduler.md`
- Create: `multimodal-inference-infra/textbook/05-vllm-architecture/03-kv-cache-manager.md`
- Create: `multimodal-inference-infra/textbook/05-vllm-architecture/04-model-runner-and-workers.md`
- Create: `multimodal-inference-infra/textbook/05-vllm-architecture/05-multimodal-execution.md`
- Create: `multimodal-inference-infra/textbook/05-vllm-architecture/06-sampling-and-output.md`
- Create: `multimodal-inference-infra/textbook/05-vllm-architecture/07-distributed-compile-and-quantization.md`
- Create: `multimodal-inference-infra/textbook/05-vllm-architecture/08-observability-failure-and-version-evolution.md`
- Modify: `multimodal-inference-infra/reference/source-registry.md`
- Modify: `multimodal-inference-infra/reference/version-baseline.md`

**Interfaces:**
- Consumes: metrics and problem vocabulary from Tasks 3 and 6.
- Produces: one coherent component model and request lifecycle used by backend and troubleshooting chapters.

- [ ] **Step 1: Select and record an official vLLM baseline**

Inspect the current official vLLM documentation, release notes, and source repository. Record exact release/tag, commit when source paths are cited, access date, and whether each chapter describes current architecture or a historical architecture. Use official primary sources only for technical claims.

- [ ] **Step 2: Build a source-call-chain worksheet before prose**

For API ingress, engine core, scheduler, KV-cache allocation, model runner, multimodal encoder, sampling, and output, record: file, class/function, caller, callee, state read, state written, and returned value. Resolve naming differences across versions before drawing diagrams.

- [ ] **Step 3: Write the eight chapters as one continuous request lifecycle**

Start with a component overview, then follow the canonical request through admission, preprocessing, scheduling, cache allocation, model execution, sampling, and streamed output. After the single-device path, add tensor/pipeline/data parallel, compilation, graph capture, quantization, metrics, failures, and version evolution.

- [ ] **Step 4: Add the complete architecture visual set**

Required: process/component architecture; end-to-end request sequence; scheduler state machine; cache block lifecycle; logical-to-physical KV map; Prefill and Decode execution paths; Worker/Executor topology; multimodal Processor/Encoder cache path; Sampling/output path; distributed topology; compilation/graph-capture boundary; and old/new architecture comparison.

- [ ] **Step 5: Cross-link every mechanism to the motivating problem and source entry**

Each vLLM mechanism chapter must link backward to Task 6 and forward to a GPU/NPU backend implication. Each cross-function figure must identify the pinned version and link to the official source locations listed in `source-registry.md`.

- [ ] **Step 6: Validate and commit**

Run: `cd multimodal-inference-infra && python tools/check_docs.py` and confirm no Part 5 heading, figure, lab-link, or source-link errors. Run all unit tests.

```bash
git add multimodal-inference-infra
git commit -m "docs: add complete versioned vLLM architecture guide"
```

### Task 8: Map NVIDIA and Ascend Execution Backends

**Files:**
- Create: `multimodal-inference-infra/textbook/06-gpu-and-ascend-backends/01-execution-stack-overview.md`
- Create: `multimodal-inference-infra/textbook/06-gpu-and-ascend-backends/02-nvidia-cuda-path.md`
- Create: `multimodal-inference-infra/textbook/06-gpu-and-ascend-backends/03-ascend-cann-path.md`
- Create: `multimodal-inference-infra/textbook/06-gpu-and-ascend-backends/04-vllm-ascend-adaptation.md`
- Create: `multimodal-inference-infra/textbook/06-gpu-and-ascend-backends/05-portability-boundaries.md`
- Create: `multimodal-inference-infra/labs/backend_probe/probe.py`
- Create: `multimodal-inference-infra/tests/test_backend_probe.py`
- Create: `multimodal-inference-infra/reference/tool-map.md`
- Create: `multimodal-inference-infra/reference/compatibility-matrix.md`

**Interfaces:**
- Produces: `BackendFacts(kind: str, available: bool, framework_versions: dict[str, str], device_names: list[str], validation_state: str, notes: list[str])`.
- Produces: `probe_nvidia() -> BackendFacts`, `probe_ascend() -> BackendFacts`, and `python -m labs.backend_probe.probe --json`.

- [ ] **Step 1: Write import-safe probe tests**

Mock module discovery and device APIs. Assert that missing CUDA or torch_npu returns `available=False` without crashing, detected versions are serialized, and hardware absence produces `Hardware Required` rather than a fake device.

- [ ] **Step 2: Implement backend probes with optional imports**

Do not import CUDA, torch_npu, vLLM, or vLLM-Ascend at module import time. Catch only expected discovery/runtime exceptions and retain diagnostic messages in `notes`.

- [ ] **Step 3: Pin primary sources for both stacks**

Use official NVIDIA CUDA/NCCL/Nsight documentation, official Ascend CANN/torch_npu/HCCL documentation, and the official vLLM-Ascend repository/docs. Record exact software versions and 910B/910C applicability where the vendor source distinguishes them.

- [ ] **Step 4: Write the five backend chapters**

Map model execution to framework, graph/compiler, operator, runtime, communication, memory, and hardware layers. Explicitly separate shared vLLM core behavior from backend replacement points and backend-specific features.

- [ ] **Step 5: Add paired visual mappings**

Required: CUDA versus CANN stack; kernel/operator launch paths; NCCL versus HCCL collective path; memory allocation and KV-cache residency; graph/compile boundaries; vLLM versus vLLM-Ascend component replacement; and a portability decision tree.

- [ ] **Step 6: Verify and commit**

Run: `cd multimodal-inference-infra && python -m pytest tests/test_backend_probe.py -v`  
Expected: PASS without accelerator hardware.  
Run the probe and preserve its JSON as an environment report only if it contains no secrets or machine identifiers beyond device names. Run document validation.

```bash
git add multimodal-inference-infra
git commit -m "docs: map CUDA and Ascend inference backends"
```

### Task 9: Build the Benchmark, Scenario, and Troubleshooting System

**Files:**
- Create: `multimodal-inference-infra/textbook/07-performance-and-troubleshooting/01-benchmark-methodology.md`
- Create: `multimodal-inference-infra/textbook/07-performance-and-troubleshooting/02-latency-throughput-memory.md`
- Create: `multimodal-inference-infra/textbook/07-performance-and-troubleshooting/03-bottleneck-classification.md`
- Create: `multimodal-inference-infra/textbook/07-performance-and-troubleshooting/04-scenario-decisions.md`
- Create: `multimodal-inference-infra/textbook/07-performance-and-troubleshooting/05-incident-runbook.md`
- Create: `multimodal-inference-infra/labs/benchmark/schema.py`
- Create: `multimodal-inference-infra/labs/benchmark/summarize.py`
- Create: `multimodal-inference-infra/tests/test_benchmark_summary.py`
- Create: `multimodal-inference-infra/cases/README.md`
- Create: `multimodal-inference-infra/cases/ttft-high.md`
- Create: `multimodal-inference-infra/cases/tpot-high.md`
- Create: `multimodal-inference-infra/cases/kv-oom.md`
- Create: `multimodal-inference-infra/cases/gpu-npu-divergence.md`

**Interfaces:**
- Produces: `RequestObservation(request_id: str, input_tokens: int, visual_tokens: int, output_tokens: int, start_ms: float, first_token_ms: float, token_times_ms: list[float], end_ms: float)`.
- Produces: `percentile(values: list[float], q: float) -> float` with linear interpolation.
- Produces: `summarize(observations: list[RequestObservation]) -> dict[str, float]` containing request count, p50/p90/p99 E2E, TTFT, TPOT, output throughput, and goodput inputs.

- [ ] **Step 1: Write metric-summary tests with hand-calculated timestamps**

Assert definitions for TTFT, E2E, inter-token latency, TPOT denominator, percentiles, empty-input validation, and exclusion rules for failed or zero-output requests.

- [ ] **Step 2: Implement pure summary functions and JSONL input/output**

Keep measurement independent from a particular serving API. Preserve raw timestamps and workload metadata so GPU and NPU runs can use the same analysis path.

- [ ] **Step 3: Write the benchmark and bottleneck chapters**

Cover warmup, arrival distribution, request mix, concurrency, visual-token accounting, latency percentiles, throughput/goodput, memory, profiling perturbation, and run-to-run variance. Provide a decision sequence for Compute-bound, Memory-bound, Communication-bound, Scheduler-bound, and Input/Processor-bound diagnoses.

- [ ] **Step 4: Write scenario decisions and incident cases**

Each case must include symptom, minimum evidence, layer hypothesis, falsification test, GPU observation, NPU observation, corrective options, regression test, and escalation boundary. Include image-count/resolution growth, long context, Prefill/Decode interference, KV OOM, unsupported operator/dtype, communication imbalance, and accuracy divergence.

- [ ] **Step 5: Add operational visuals**

Required: benchmark timeline; latency decomposition; roofline-style classification explanation; optimization decision tree; TTFT/TPOT diagnostic tree; OOM memory-accounting tree; GPU-to-NPU conclusion-transfer checklist; and incident triage swimlane.

- [ ] **Step 6: Verify and commit**

Run: `cd multimodal-inference-infra && python -m pytest tests/test_benchmark_summary.py -v`  
Expected: PASS.  
Run document validation and confirm Part 7 and case files meet the source/figure contract.

```bash
git add multimodal-inference-infra
git commit -m "feat: add inference benchmarking and troubleshooting system"
```

### Task 10: Integrate, Audit, and Publish the First Complete Edition

**Files:**
- Modify: `multimodal-inference-infra/README.md`
- Modify: `multimodal-inference-infra/reference/chapter-manifest.json`
- Modify: `multimodal-inference-infra/reference/source-registry.md`
- Modify: `multimodal-inference-infra/reference/version-baseline.md`
- Modify: `multimodal-inference-infra/reference/glossary.md`
- Modify: `multimodal-inference-infra/reference/formulas.md`
- Modify: `multimodal-inference-infra/reference/tensor-shapes.md`
- Modify: `multimodal-inference-infra/reference/metrics.md`
- Modify: `multimodal-inference-infra/reference/tool-map.md`
- Modify: `multimodal-inference-infra/reference/compatibility-matrix.md`

**Interfaces:**
- Consumes: all earlier chapters, labs, cases, sources, and diagrams.
- Produces: one navigable, internally consistent first edition with no missing contract items.

- [ ] **Step 1: Run full automated verification**

Run: `cd multimodal-inference-infra && python -m pytest -v`  
Expected: all CPU/local tests PASS; accelerator tests are explicitly marked and skipped only when hardware is absent.  
Run: `cd multimodal-inference-infra && python tools/check_docs.py`  
Expected: exit `0` with no missing chapters, headings, figures, lab links, or validation states.

- [ ] **Step 2: Audit every figure against the relevant formula and source**

For each manifest entry, verify terminology, tensor dimensions, call direction, state transition, source version, caption, legend, and reading order. Split any unreadable global diagram into an overview plus local diagrams.

- [ ] **Step 3: Audit model/framework/backend separation**

Search Part 2 for serving-engine concepts and retain them only in explicitly labeled comparison notes. Search Parts 4–6 for model-structure claims and link them back to Part 2 rather than redefining them inconsistently.

- [ ] **Step 4: Audit evidence and validation status**

Every version-sensitive claim must map to a source-registry row. Every command, result table, and performance number must state environment and one of `Verified`, `Syntax/Logic Checked`, or `Hardware Required`. Remove untraceable numbers rather than weakening the label.

- [ ] **Step 5: Walk both reading routes**

Sequential route: Foundations → Native model → Native generation → Problems → vLLM → Backends → Performance. Incident route: symptom → metric definition → runbook → backend layer → vLLM mechanism → native model. Repair broken links and missing prerequisite summaries.

- [ ] **Step 6: Run repository hygiene checks**

Run: `git diff --check`  
Expected: no whitespace errors.  
Run: `git status --short` and confirm `sources/` is unchanged.

- [ ] **Step 7: Commit the integrated edition**

```bash
git add multimodal-inference-infra
git commit -m "docs: complete first multimodal inference infra edition"
```

## Review Checkpoints

- After Task 3: review learning depth, vocabulary, and figure style before model-specific writing expands.
- After Task 5: run the canonical request through the native model and generation flow where hardware permits; review whether every intermediate result is understandable.
- After Task 7: review the entire vLLM request lifecycle for architectural continuity and version consistency.
- After Task 8: have an engineer familiar with the production Ascend stack review the compatibility matrix and unsupported/conditional paths.
- After Task 10: run a reader acceptance session against the completion outcomes in the design specification.
