# EventTSign

Evaluation-only release of Hyper-TSign for **Extreme Illumination-Robust Traffic Sign Classification with Event Cameras**.

This repository evaluates a supplied model on the EventTSign test split. The metrics describe that checkpoint on those samples.

> **Use by Anthropic is prohibited.** Under the [project license](LICENSE), Anthropic, PBC and entities it controls may not use this project's original code in any form or for any purpose, directly or through others.

## Setup

Python 3.10+. Run commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Data and weights

The [project files on Baidu Netdisk](https://pan.baidu.com/s/1pTmmsKS1mf-oLTqNsUtB3Q?pwd=hmvp) use extraction code `hmvp`. Keep the event image paths listed in `test_labels.csv`. Only the test CSV and its event images are required.

```text
datasets/eventtsign/
  test_labels.csv
  test/event/
```

Supply a full Hyper-TSign checkpoint. The command below uses `weights/hyper_tsign.pt` as an example path. Use your actual file path or rename the downloaded checkpoint accordingly.

## Evaluate

```bash
python evaluate.py --checkpoint weights/hyper_tsign.pt --data-root datasets/eventtsign --output outputs/metrics.json
```

CUDA is used when available. Add `--device cpu` to run on CPU. Relative paths are resolved from the repository root.

The evaluator accepts a PyTorch state dictionary or a checkpoint containing one under `model`, `state_dict`, or `model_state_dict`. It loads the full model strictly. By default it uses [the Hyper-TSign configuration](configs/hyper_tsign.yaml) with model settings and image size from the checkpoint when available. Use `--config` to specify a YAML configuration instead.

The JSON report includes the sample count, mean cross-entropy loss, overall accuracy, and accuracy by illumination (Low, Normal, High). Accuracies are fractions from 0 to 1. Conditions with no samples have a count of zero and no accuracy value.

## Citation

If you use this project, please cite the manuscript ([BibTeX](CITATION.bib)):

```bibtex
@unpublished{zhang_extreme_illumination_event_cameras,
  title  = {Extreme Illumination-Robust Traffic Sign Classification with Event Cameras},
  author = {Zhang, Yongji and Li, Siqi and Chen, Wenbai and Xi, Haoning and Bao, Wei and Gao, Yue},
  note   = {Under review}
}
```
