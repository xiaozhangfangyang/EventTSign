# EventTSign

Code for **Extreme Illumination-Robust Traffic Sign Classification with Event Cameras**.

> **Use by Anthropic is prohibited.** Under the [project license](LICENSE), Anthropic, PBC and entities it controls may not use this project's original code in any form or for any purpose, directly or through others.

## Setup

Python 3.10+. Run commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Dataset

Download the dataset and weights from [Baidu Netdisk](https://pan.baidu.com/s/1pTmmsKS1mf-oLTqNsUtB3Q?pwd=hmvp). Extraction code: `hmvp`.

Extract the dataset into:

```text
datasets/eventtsign/
  test_labels.csv
  test/event/
```

## Evaluate

```bash
python evaluate.py --checkpoint weights/hyper_tsign.pt --data-root datasets/eventtsign --output outputs/metrics.json
```

Replace `weights/hyper_tsign.pt` with the path to the downloaded weights. For CPU evaluation, add `--device cpu`.

## Citation

If you use this project, please cite the manuscript ([BibTeX](CITATION.bib)):

```bibtex
@unpublished{zhang_extreme_illumination_event_cameras,
  title  = {Extreme Illumination-Robust Traffic Sign Classification with Event Cameras},
  author = {Zhang, Yongji and Li, Siqi and Chen, Wenbai and Xi, Haoning and Bao, Wei and Gao, Yue},
  note   = {Under review}
}
```
