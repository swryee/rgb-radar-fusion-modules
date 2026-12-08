# RGB–Radar Fusion Modules | 面试展示代码

Selected, data-free implementation excerpts from a larger detection research codebase, not a complete reproduction of its training pipeline. No evaluation numbers, datasets, weights or private paths are included. This repository is public; its synthetic-tensor tests have not yet been executed in the available local environment (PyTorch is not installed).

[Project board](https://github.com/users/swryee/projects/1) · [Repository](https://github.com/swryee/rgb-radar-fusion-modules)

## What this demonstrates

- **ReliableSpatialAlign** (`fusion/reliable_spatial_align.py`): RGB-guided coarse-to-fine radar feature alignment across P3/P2. Learnable grouped offsets use a single final feature resampling to reduce avoidable interpolation blur; a per-group reliability map modulates the aligned output. Offset and modulation heads initialize to the identity transform.
- **ConsistencyGroupGate** (`fusion/consistency_group_gate.py`): groups the spatial fusion gates by channel and uses learned RGB–radar agreement as an additional logit cue. The residual output interpolates between base and enhanced features. Switches for `groups` and `consistency` support architectural ablations; zero-initialized output heads preserve a known starting behavior.
- **Data-free validation** (`tests/test_modules.py`): checks initial identity/interpolation behavior, ablation switches and finite gradients using synthetic tensors only.

The two modules are independent demonstrations of two fusion stages; this small repository does **not** claim to include a complete detector, trained model or benchmark reproduction. The agreement map is a learned similarity cue, **not** a calibrated probability of radar correctness. No numerical performance claim is made.

## Try locally

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

```python
import torch
from fusion import ReliableSpatialAlign, ConsistencyGroupGate

align = ReliableSpatialAlign(8, 8, 8, 8, groups=4).eval()
r2, i2 = torch.randn(1, 8, 12, 12), torch.randn(1, 8, 12, 12)
r3, i3 = torch.randn(1, 8, 6, 6), torch.randn(1, 8, 6, 6)
aligned_radar = align([r2, i2, r3, i3])

fuse = ConsistencyGroupGate(16, 8, 8, groups=4).eval()
base, enhanced = torch.randn(1, 16, 12, 12), torch.randn(1, 16, 12, 12)
out = fuse([base, enhanced, i2, aligned_radar])
print(out.shape)
```

The example illustrates tensor interfaces rather than a trained end-to-end detector. The components require PyTorch, but not the original detector fork, GPU, private dataset or weights.

## Interview talking points / 面试介绍

1. **Problem framing:** radar and RGB can differ in feature location and reliability, so naive feature concatenation is brittle.
2. **Implementation:** explain P3-to-P2 offset composition, grouped warping, single-resampling design and zero-initialized offsets; explain grouped residual gating and the agreement branch.
3. **Engineering trade-offs:** extra projection/warping increases compute; stability, tensor shape contracts and ablations are explicitly testable. Do not equate the initial identity test with trained-model accuracy.
4. **Scope:** this repository is an isolated code sample, intentionally omitting private data and experimental numbers. Full project results should only be discussed when independently cleared for disclosure.

## Provenance and disclosure review

Selected from the project owner's server workspace and released after the owner's review and confirmation of publication rights. `fusion/consistency_group_gate.py` corresponds to a standalone consistency-gate module; `fusion/reliable_spatial_align.py` corresponds to the standalone spatial-alignment module. Third-party framework sources and model checkpoints are not copied. No open-source license is asserted here; reuse permissions should be discussed with the owner.
