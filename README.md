# Continuous-Time Focal Loss (CT-FL) & Redstone Neural ODE CRM Framework

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Implementasi **Continuous-Time Focal Loss with Time-Decay Weighting** to handle extreme class imbalances (*extreme class imbalance*, like *churn* dominance vs. rare *lead* conversion) on a continuous time trajectory based AI CRM system (*continuous-time trajectories*).

Designed as a core module that can be comparatively tested on **RDX002** (frame *baseline* Neural ODE + *Adjoint Sensitivity Method* + *Feature-wise Linear Modulation / FiLM* without repulsion field)

---

## Architectural & Mathematical Summary

### 1. Continuous-Time Focal Loss dengan Time-Decay Weighting
To dampen the gradient dominance of easy samples (*easy negatives*, $p_t \to 1$) and forces focus on *hard positives* at any point in the interactionl $t_i$:

$$\mathcal{L}_{\text{CT-FL}} = \frac{1}{N} \sum_{i=1}^{N} \omega(t_i) \cdot \alpha_t \left(1 - p(t_i)\right)^\gamma \operatorname{BCE}\left(p(t_i), y_i\right)$$

Di mana:
* $p(t_i) = \sigma\left(W_h \cdot h(t_i) + b\right)$ is the predictive probability derived from the integration of the hidden paths $h(t)$ at time $t_i$.
* $\gamma \ge 0$ (*Focusing Parameter*) control the rate of emphasis on predictions that are already certain/easy.
* $\alpha_t$ balance the weights between target classes.
* $\omega(t_i) = \exp\left(-\lambda \max\left(0, t_{\text{now}} - t_i\right)\right)$ weighting time decay (*time decay*) so that more recent *lead* interactions have a stronger influence than outdated history.

### 2. Integration FiLM & Adjoint ODE Solver
* **FiLM (*Feature-wise Linear Modulation*):** Injecting *lead* context metadata into the latent representation via linear scaling and shifting:
  $$\operatorname{FiLM}(h, c) = \left(1 + \gamma_{\text{film}}(c)\right) \odot h + \beta_{\text{film}}(c)$$
* **Adjoint Sensitivity Method (`odeint_adjoint`):** Computes gradients *backward-in-time* with memory complexity $O(1)$ over the number of solver steps, avoiding VRAM bloat due to storing excess *intermediate states*.

---

## Software Version Requirements (System Requirements)

Make sure your development environment meets the following minimum specifications before running the module:

* **Python** 3.10+
* **PyTorch** 2.1.0+ Optional CUDA support for GPU acceleration
* **torchdiffeq** 0.2.3+ Required for `odeint_adjoint`
*  **NumPy** 1.24.0+ Required for numeric array computation
*  **scikit-learn** 1.3.0+ Calculation of `ROC-AUC` and `PR-AUC` metrics
*  **python_dotenv** 1.0.0+ Optional, to load variables from `.env`

---

## Installation (Step-by-Step)

Copy and run the following commands in sequence on your terminal:

```bash
# 1. Clone repository to local directory
git clone [https://github.com/arelarez/FL-lab.git](https://github.com/arelarez/FL-lab.git)
cd FL-lab

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows (PowerShell): .venv\Scripts\Activate.ps1

# 3. Update pip and install main dependencies
pip install --upgrade pip
pip install torch torchdiffeq numpy scikit-learn python-dotenv
```
