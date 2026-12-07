# Yuxin Decode

**How many tokens should an inference engine speculate on this request?**

[Interactive trace explorer](https://qwsvd.github.io/yuxin-decode/) · [中文说明](docs/zh.md) · [Raw measurements](docs/results.json) · [Implementation](draftscope/decode.py)

Guo Yuxin (郭禹鑫) · MIT · Python 3.11+ · CPU first

A small, inspectable PyTorch inference engine for studying a practical problem in editing and completion workloads. Copying a familiar passage can justify verifying several guesses together. An open-ended answer can waste that work. Yuxin Decode records each decision, the rejected suffix and the resulting KV cursor. You can replay a run without installing a model.

### What happened on one laptop?

Qwen2.5-0.5B-Instruct, Ryzen 7 6800H, Windows, four CPU threads, FP32, batch one. Median generation milliseconds over three trials per cell. Lower is better.

| Synthetic prompt | Tokens | Greedy | Fixed, up to 8 | Yuxin adaptive | Adaptive vs greedy |
|---|---:|---:|---:|---:|---:|
| Chinese copy | 35 | 4046 | **1355** | 1838 | 2.20× |
| Python edit | 42 | 5232 | **2655** | 2668 | 1.96× |
| Open question | 64 | 7685 | 8549 | **6737** | 1.14× |
| Repeated rows | 30 | 3628 | **1511** | 1821 | 1.99× |

**The fixed policy won three of four medians.** The adaptive policy had the lowest median on the open question. Three trials on a shared laptop are noisy. Background activity was uncontrolled. These observations do not establish a universal speedup, production savings or an advantage over another serving engine.

All three paths produced identical IDs in all runs. An independent Transformers 4.57.6 eager forward pass matched **171/171** greedy positions, including stop tokens. Output quality is a separate question. For example, the repeated-row prompt asked for twelve rows and the base model repeated only three.

### Reproduce

From the repository root, use a fresh Python environment. Allow about 1 GB for the download and several GB of free RAM. The downloader checks SHA-256 against a pinned revision. Set `HF_ENDPOINT` to use a compatible mirror.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m draftscope.fetch
python -m draftscope.bench --out local.json
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [localhost](http://127.0.0.1:8000), load your JSON and select **Next rejection**. The green prefix survives. The cursor rolls back before the next forward pass. Reports contain prompts and outputs. Keep private traces local.

```sh
python -m draftscope.bench --prompt "Repeat exactly: cache cache cache" --tokens 32 --out local-custom.json
python -m draftscope.bench --out local-after.json
python -m draftscope.compare local.json local-after.json --tolerance 0.15
python -m pip install "transformers==4.57.6"
python -m draftscope.reference docs/results.json
```

Compare two runs of the same workload on the same hardware. The gate fails on output drift, missing modes or a median slowdown over the chosen tolerance. It cannot control thermal or scheduling noise. The optional reference check uses teacher forcing on the saved token sequence. Each matching argmax validates the next greedy choice given the verified prefix.

### Inside one step

1. **Propose.** Index suffixes up to six tokens long. Retrieve the continuation of the latest previous match. No draft model is loaded.
2. **Budget.** For each feasible width k, estimate committed tokens as one plus the sum of prefix survival probabilities through k. Divide by estimated verification milliseconds. Choose the highest ratio, including zero. Statistics are local to the request and grouped by suffix length (1, 2, 3+). A two-observation prior uses survival 0.75 to the power of depth. Unseen costs use a linear prior of 12% extra per candidate. Measured costs use a 0.3 moving-average update. Every twelfth round probes the available maximum. These are experimental heuristics. Sparse buckets and noisy timing can make poor choices.
3. **Verify.** Run the pending token and draft together with absolute-position causal masking, rotary embeddings and grouped-query attention. Accept the longest matching prefix, then emit the target correction or bonus token unless stopped.
4. **Commit.** The cache represents all emitted context except the last token. Advance the cursor by the emitted count. Stale slots are excluded from attention and overwritten on reuse. Rollback changes a cursor without copying the cache.

The timer includes prefill, lookup, policy decisions, verification and trace bookkeeping. It excludes loading, tokenization and report serialization. One short greedy warmup precedes the suite. Mode order rotates by repetition. Each displayed trace is the run nearest its median. Counts include EOS when present. Floating-point changes near ties can change argmax, so the benchmark aborts on divergence. Sampling, batching, quantization and distributed serving are outside this version. CUDA is an unverified optional path.

### Can the model edit the right clause?

A separate [12-case Chinese probe](docs/edits.json) repeats the same number in three clauses. A model chooses one line and deterministic code applies one unique replacement there. Qwen restricted to digit logits got **3/12** exact edits. Character overlap got **8/12**. This is a useful failure case for routing and human review. The probe is synthetic, tiny and public.

```sh
python -m draftscope.edits
python -m draftscope.edits --export
python -m draftscope.edits --answers answers.json --label "provider / exact model revision"
```

Export prints prompts keyed by case ID. Supply a JSON object mapping every ID to its raw answer. Record the provider revision, date, constraints, token usage, retries and billed cost separately. Unconstrained answers and restricted digit logits have different interfaces. No GPT or Claude results or cost claims are reported.

### Research lineage and next experiments

Built on [speculative decoding](https://arxiv.org/abs/2211.17192), [prompt lookup decoding](https://github.com/apoorvumang/prompt-lookup-decoding) and [Qwen2.5 weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). The named policy is a local experimental implementation. No priority claim is made. Model weights retain their upstream license.

The next useful experiment is a held-out width sweep across prompt lengths with randomized paired trials and uncertainty intervals. Then profile memory traffic, implement a GPU verification path and measure goodput under concurrent arrivals. Contributions with reproducible regressions or counterexamples are welcome. Development used AI coding assistance.
