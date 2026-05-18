# Domain-Factored Untrained Deep Prior for Spectrum Cartography

<p align="center">
  <img src="pics/unn_architecture.png" alt="Domain-factored untrained neural network architecture for spectrum cartography" width="720"/>
</p>

<p align="center">
  <a href="https://doi.org/10.1109/LSP.2025.3599714"><b>Paper (IEEE Signal Processing Letters)</b></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/XiaoFuLab/Radio-map-simulator"><b>Radio map simulator</b></a>
</p>

PyTorch code to reproduce experiments from **Domain-Factored Untrained Deep Prior for Spectrum Cartography** (Timilsina, Shrestha, Cheng, Fu, *IEEE SPL*, 2025). The method uses an **untrained** convolutional decoder (**Deep Decoder**–style architecture) as a spatial prior for radio-map estimation, with a **domain-factored** formulation for spectrum cartography.

---

## Table of contents

- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Reproducing experiments](#reproducing-experiments)
- [Results (figures)](#results-figures)
- [Citation](#citation)

---

## Repository layout

| File | Role |
|------|------|
| [`demo_UNN.ipynb`](demo_UNN.ipynb) | Main entry point: configure data paths, hyperparameters, and run optimization. |
| [`network.py`](network.py) | Untrained decoder (`deepdecoder`); adapted from the Deep Decoder line of work (see in-file link). |
| [`configs.py`](configs.py) | Masks, quantization bins, learning rates, regularization. |
| [`quantization_model_log.py`](quantization_model_log.py) | Log-domain quantization and probit likelihood helpers. |
| [`CostFunction.py`](CostFunction.py) | Data fidelity + regularization objective. |
| [`Trans.py`](Trans.py) | Log transform and inverse. |
| [`qmc_utils.py`](qmc_utils.py) | Loading data / tensors for experiments. |
| [`sample_data/`](sample_data/) | Small **demo** radio-map scenario (e.g. `10.mat`) to try the notebook without generating new data. |
| [`pics/`](pics/) | Figures for this README (`unn_architecture.png`, `sc_unn.png`, `table1.png`–`table4.png`). |

---

## Setup

**Python** 3.9+ recommended (match your `requirements.txt` environment).

```bash
cd Radio-Map-Estimation-Untrained-Neural-Network
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Use a CUDA build of PyTorch if you rely on GPU in the notebook.

Synthetic radio-map data can also be produced with **[XiaoFuLab/Radio-map-simulator](https://github.com/XiaoFuLab/Radio-map-simulator)**; this notebook loads **`.mat`** files (see [`sample_data/`](sample_data/) and [`qmc_utils.py`](qmc_utils.py)).

---

## Reproducing experiments

1. Open **[`demo_UNN.ipynb`](demo_UNN.ipynb)** in Jupyter or VS Code.
2. Set the data path in the notebook using **[`sample_data/`](sample_data/)** (e.g. [`sample_data/10.mat`](sample_data/10.mat)) or another compatible **`.mat`**, or data exported from the simulator linked above.
3. Run cells in order to match the paper’s experimental protocol.

---

## Results (figures)

<p align="center">
  <img src="pics/sc_unn.png" alt="Spectrum cartography result using an untrained neural network prior" width="720"/>
</p>

For definitions of notation, losses, and the full algorithm, see the **IEEE SPL** paper linked above.

### Ablation on decoder architecture

![Ablation on decoder architecture](pics/table1.png)

### Two untrained network configurations

![Comparison of two untrained neural network setups](pics/table2.png)

### Varying architecture hyperparameters

![Architecture parameter study](pics/table3.png)

### Hyperparameter robustness

Regularization weights **λ**, learning rates **α** and **β**, and **init** (initialization of the untrained network parameters).

![Hyperparameter robustness](pics/table4.png)

---

## Citation

If you use this code, please cite:

```bibtex
@article{timilsina2025domain,
  author={Timilsina, Subash and Shrestha, Sagar and Cheng, Lei and Fu, Xiao},
  journal={IEEE Signal Processing Letters},
  title={Domain-Factored Untrained Deep Prior for Spectrum Cartography},
  year={2025},
  volume={32},
  pages={3440--3444},
  doi={10.1109/LSP.2025.3599714}
}
```

IEEE Xplore: [https://doi.org/10.1109/LSP.2025.3599714](https://doi.org/10.1109/LSP.2025.3599714)
