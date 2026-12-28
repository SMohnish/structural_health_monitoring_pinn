#  Structural Health Monitoring (SHM) — Multi-Task Physics-Guided Neural Network

A generalized, end-to-end **Structural Health Monitoring (SHM)** pipeline for **simply supported Euler–Bernoulli beams(To be made to generalise in future)**. Given only a beam's physical properties $(L, q, EI_0)$ and **8 noisy deflection sensor measurements**, a multi-task neural network:

1. **Detects** whether the beam is **Healthy** or **Cracked** (binary classification).
2. **Localizes & characterizes** the crack parameters: normalized location ($x_c/L$), severity/depth ($d$), and width ($\sigma$).
3. **Verifies** the synthetic solver and predicted crack responses against **ANSYS MAPDL (`BEAM188`)**.
4. **Visualizes** parameter-space error vectors and 3D deflected beam point clouds in **ParaView** (`.vtk`).

---

## Key Results Summary

| Metric | Value |
| :--- | :--- |
| **PyMAPDL Solver Verification (5 samples)** | **0.0494%** mean relative $L_2$ error |
| **Test Set Detection Accuracy (180 unseen beams)** | **98.33%** (Baseline raw features: 80.56%) |
| **Precision / Recall / F1 Score** | **98.43% / 99.21% / 98.81%** |
| **Crack Location MAE ($x_c / L$)** | **4.65%** of beam length (Baseline: 12.39%) |
| **Crack Depth MAE ($d$)** | **5.97%** |
| **Crack Width MAE ($\sigma$)** | **0.92%** of beam length |

---

## 1. Physical Mechanism & Mathematical Formulation

### Governing Equation (Euler–Bernoulli Beam)
A simply supported beam of length $L$, under a uniform distributed load $q$, with spatially varying flexural rigidity $EI(x)$ satisfies:

$$\frac{d^2}{dx^2}\left(EI(x)\frac{d^2 w}{dx^2}\right) = q, \qquad w(0) = w(L) = 0, \quad M(0) = M(L) = 0$$

### Crack Stiffness Degradation Model
A localized crack at normalized position $\xi_c = x_c / L \in [0, 1]$ with depth (fractional stiffness drop) $d$ and Gaussian width $\sigma$ is modeled as a smooth reduction in flexural rigidity:

$$EI(\xi) = \begin{cases} EI_0, & \text{Healthy } (\text{is\_cracked} = 0) \\ EI_0 \left[1 - d \exp\!\left(-\dfrac{1}{2}\left(\dfrac{\xi - \xi_c}{\sigma}\right)^2\right)\right], & \text{Cracked } (\text{is\_cracked} = 1) \end{cases}$$

where $\xi = x / L$.

### Feature Engineering — The Dimensionless Healthy Residual ($\Delta w$)
Using raw deflections $[L, q, EI_0, w_0 \dots w_7]$ forces the neural network to waste capacity learning the cubic/quartic scaling law $w \propto qL^4 / EI_0$. Instead, we compute the **exact analytical healthy beam deflection** at every sensor location $\xi_i$:

$$w_{\text{healthy}}(\xi_i) = \frac{q L^4}{24 EI_0}\left(\xi_i^4 - 2\xi_i^3 + \xi_i\right)$$

and normalize by the healthy midspan maximum deflection:

$$w_{\text{healthy, max}} = \frac{5 q L^4}{384 EI_0}$$

This yields two physics-guided dimensionless feature sets for all $8$ sensors:
* **Normalized deflection:** $\hat{w}_i = \dfrac{w_{\text{noisy}, i}}{w_{\text{healthy, max}}}$
* **Dimensionless crack residual:** $\Delta w_i = \dfrac{w_{\text{noisy}, i} - w_{\text{healthy}, i}}{w_{\text{healthy, max}}}$

Combined with the beam scale parameters $[L, q, EI_0]$, the model receives **19 input features**.

---

## 2. Dataset & Preprocessing

* **Total Samples:** `1,200` beams (generated with a custom C++ FEM solver, corrupted with sensor noise).
* **Split (Stratified, Shuffled 70 / 15 / 15):**
  * **Train:** `840` beams (`70.00%` cracked / `30.00%` healthy)
  * **Validation:** `180` beams (`70.00%` cracked / `30.00%` healthy)
  * **Test (Unseen):** `180` beams (`70.00%` cracked / `30.00%` healthy)
* **Leakage Prevention:** `StandardScaler` is fit **strictly on `train.csv`**, saved to `outputs_generalised/scaler.joblib`, and applied to `val.csv`, `test.csv`, and single-beam inference.

---

## 3. Model Architecture & Training (`GeneralisedBeamNet`)

A shared MLP backbone feeds two task-specific heads with **physically bounded output activations**:

```text
Input (19 features)
  └─ Linear(19 → 128) → SiLU → Dropout(0.15)
  └─ Linear(128 → 256) → SiLU → Dropout(0.15)
  └─ Linear(256 → 128) → SiLU
  └─ Linear(128 → 64)  → SiLU
       ├─ Classification Head: Linear(64 → 1)  → logit (BCEWithLogitsLoss)
       └─ Regression Head:     Linear(64 → 3)  → [xc, depth, sigma]
            • xc    = sigmoid(raw_0)                  ∈ [0, 1]
            • depth = sigmoid(raw_1)                  ∈ [0, 1]
            • sigma = 0.005 + 0.145 * sigmoid(raw_2)  ∈ [0.005, 0.15]
![alt text](outputs_generalised/generalised_loss_history.png)
