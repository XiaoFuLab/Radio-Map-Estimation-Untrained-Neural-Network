# Domain-Factored Untrained Deep Prior for Spectrum Cartography

![Spectrum Cartography with Untrained Neural Network](sc_unn.png)

This repository contains the code to reproduce the experiments in the paper:  

[**"Domain-Factored Untrained Deep Prior for Spectrum Cartography"**](https://arxiv.org/pdf/2501.14116)

## Citation

If you use this work, please cite the paper using the following BibTeX entry:

```bibtex
@article{timilsina2025domain,
  title={Domain-Factored Untrained Deep Prior for Spectrum Cartography},
  author={Timilsina, Subash and Shrestha, Sagar and Cheng, Lei and Fu, Xiao},
  journal={arXiv preprint arXiv:2501.14116},
  year={2025}
}
```


## Prerequisites

1. **Install Dependencies**
   - Use the `requirements.txt` file to install the necessary Python packages:
     ```bash
     pip install -r requirements.txt
     ```


---

## Steps to Reproduce Experiments

- Open the `demo_UNN.ipynb` notebook to run the experiments.

---

## Results
 **Please check the paper for detail notations and algorithm.**
### Ablation study on decoder architecture. 
![table1](table1.png)

### Trying two different untrained neural network.
![table2](table2.png)

### Changing the architecture parameters.
![table3](table3.png)

### Hyperparameter robustness (lambda are regularization parameters, alpha and beta are learning rates and init means how the parameter of UNN are initialized.).
![table4](table4.png)
