# DGMark

# DGMark

Core implementation of **DGMark: Backdoor-Free and Multi-Bit Black-Box Watermarking for Dynamic Graph Link Prediction**.

DGMark constructs temporal carriers from natural dynamic graph histories, embeds binary signatures through paired temporal responses, and verifies model ownership using black-box prediction scores.

This repository provides the method-level implementation, not the complete experimental training framework. No third-party graph model implementations, datasets, checkpoints, experimental keys, or recorded results are bundled.

## Contents

| Module | Function |
| --- | --- |
| `dgmark/windows.py` | Snapshot transition and activity scoring |
| `dgmark/candidates.py` | Snapshot and event-stream candidate construction |
| `dgmark/selection.py` | Candidate filtering, gradient alignment, snapshot selection |
| `dgmark/event_selection.py` | Event-stream selection and gradient-conflict constraints |
| `dgmark/response.py` | Paired temporal prediction responses |
| `dgmark/embedding.py` | Watermark loss and joint optimization objective |
| `dgmark/verification.py` | Score-only bit extraction and verification |
| `dgmark/fisher_ownership_verification.py` | One-sided Fisher exact test and CLI |

## Installation and checks

Install PyTorch appropriate for your CPU or CUDA environment, then run the following from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m examples.score_only
```

The example uses synthetic scores only; it does not reproduce any empirical result.

## Integration with a link prediction model

DGMark expects a callable `predict(edge, history_end)` that returns the scalar link probability for the specified query and history. For a snapshot model, `history_end` is the exclusive prefix endpoint; for an event-stream model, it is the query timestamp. If the model returns logits, apply sigmoid before passing probabilities to DGMark. Keep history, neighbor sampling, and model state consistent with the original experiment. During embedding and gradient-based carrier selection, predictions must be differentiable tensors; during verification, only scalar scores are needed.

### Carrier construction

For snapshots, call `snapshot_candidates` with sparse adjacency matrices, held-out validation edges and their labels, and the target snapshot index. For event streams, call `event_candidates` with aligned source, destination, timestamp arrays and supervision-disjoint validation indices. Do not use test queries for carrier selection. The event candidate sampler follows the GraphMixer MOOC variant; model- and dataset-specific sampling and preprocessing are external to this package.

Compute clean responses with `clean_candidate_responses`. For the snapshot path, `prepare_snapshot_candidates` filters and ranks candidates. For event streams, rank or filter the clean candidate pool according to the chosen experiment, then annotate each candidate with a `time_bucket` using the quantile or equal-width helper in `event_selection.py`.

Provide the reference task gradient on the chosen trainable parameters (in consistent order) and a differentiable response callback:

```python
from dgmark.response import carrier_response, clean_candidate_responses
from dgmark.selection import prepare_snapshot_candidates, score_candidates, select_snapshot

# candidates, predict, params, task_gradient and seed are supplied by the caller.
clean = clean_candidate_responses(candidates, predict)
pool = prepare_snapshot_candidates(clean)
scored = score_candidates(pool, lambda c: carrier_response(predict, c),
                          params, task_gradient)
carriers = select_snapshot(scored, num_bits=32, seed=seed)
```

The reference task gradient is computed by the external training framework using task supervision. Snapshot selectors preserve the original greedy selection variants, including the relaxed diversity fallback in `select_snapshot` and the strict variant in `select_snapshot_strict`. Event-stream selectors preserve GraphMixer, TGAT and DyGFormer selection variants. Conflict-aware selection requires `keep_gradient=True` during scoring. Selector weights, response filters, task-gradient batches, time buckets, and other experiment settings must be provided as appropriate. The provided seed is a caller input; do not reuse public example values for actual private ownership keys.

### Embedding

```python
from dgmark.embedding import carrier_watermark_loss, joint_loss

# task_loss, predict, carriers, margin and wm_weight are supplied by the caller.
wm_loss, responses = carrier_watermark_loss(predict, carriers, margin)
loss = joint_loss(task_loss, wm_loss, wm_weight)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

The loss uses the score order `[q1 early, q1 late, q2 early, q2 late]`. The vectorized `watermark_loss` also accepts a tensor of these four scores per carrier. The snapshot output-loss module retains the optional softplus and worst-bit aggregation variants from the original implementation. Model-specific training loops, update frequency, checkpoint handling, and data loaders are not included. The snippet illustrates integration rather than a complete training script.

### Verification

```python
from dgmark.verification import extract_bits, verify

# predict is now the score-only interface of the model being verified.
extracted = extract_bits(predict, carriers)
report = verify([c['bit'] for c in carriers], extracted, alpha=0.01)
```

The extracted bit is 1 if the paired response is strictly positive, otherwise 0. The ownership decision uses the one-sided Fisher exact test for positive association between owner and extracted bits, with `p_F <= alpha`. The report includes the watermark success rate and Fisher p-value. Keep the actual carrier set and signature private.

## External models

The original experiments use external dynamic graph link prediction architectures, including DTFormer, GCLSTM, TGAT, GraphMixer and DyGFormer. Obtain their implementations separately and follow their respective licensing terms. Relevant upstream references include [DTFormer](https://arxiv.org/abs/2407.18523) and [DyGLib](https://github.com/yule-BUAA/DyGLib). DGMark does not redistribute their model architectures, training frameworks or utilities in this repository.

## Scope

The core algorithms are separated from the original experiment-specific code. Model-specific adapters, preprocessing, exact sampling configurations and full experiment launchers are not provided. Therefore, running the tests or synthetic example is not equivalent to reproducing the paper's complete experimental tables.
