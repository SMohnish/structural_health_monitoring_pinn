# Structural Health Monitoring (SHM) — Multi-Task Physics-Guided Neural Network

An end-to-end, physics-guided **Structural Health Monitoring (SHM)** pipeline for **simply supported Euler–Bernoulli beams** (designed as a generalizable foundation for broader boundary conditions and load cases). Given a beam's physical properties $(L, q, EI_0)$ and **8 noisy deflection sensor measurements**, a multi-task neural network:

1. **Detects** whether the beam is **Healthy** or **Cracked** (binary classification).
2. **Localizes & characterizes** the crack parameters: normalized location ($x_c/L$), severity/depth ($d$), and Gaussian width ($\sigma$).
3. **Verifies** both the synthetic C++ FEM solver and the neural network's predicted crack responses against **ANSYS MAPDL (`BEAM188`)**.
4. **Visualizes** parameter-space error vectors and 3D deflected beam point clouds in **ParaView** (`.vtk`).

---

## Key Results Summary

| Benchmark / Metric | Value | Source |
| :--- | :--- | :--- |
| **PyMAPDL Solver Verification (5 samples)** | **0.0494%** mean relative $L_2$ error | [`outputs/verify_mapdl_summary.csv`](outputs/verify_mapdl_summary.csv) |
| **Unseen Test Set Detection Accuracy (180 beams)** | **98.89%** (`TN=53, FP=1, FN=1, TP=125`) | [`outputs_generalised/test_predictions.csv`](outputs_generalised/test_predictions.csv) |
| **Precision / Recall / F1 Score** | **99.21% / 99.21% / 99.21%** | [`outputs_generalised/test_predictions.csv`](outputs_generalised/test_predictions.csv) |
| **Crack Location MAE ($x_c / L$)** | **4.55%** of beam length (raw head; 4.98% post-threshold) | [`outputs_generalised/test_xc_parity.png`](outputs_generalised/test_xc_parity.png) |
| **Crack Depth MAE ($d$)** | **5.90%** (raw head; 6.00% post-threshold) | [`outputs_generalised/test_depth_parity.png`](outputs_generalised/test_depth_parity.png) |
| **Crack Width MAE ($\sigma$)** | **0.96%** of beam length (raw head; 0.97% post-threshold) | [`outputs_generalised/test_sigma_parity.png`](outputs_generalised/test_sigma_parity.png) |
| **Final Inference Verification — Sample ID 0 (Cracked)** | **0.4158%** PyMAPDL deflection rel. $L_2$ error | [`outputs_generalised/verify_pred_mapdl_id0.png`](outputs_generalised/verify_pred_mapdl_id0.png) |
| **Final Inference Verification — Sample ID 1 (Healthy)** | **0.0713%** PyMAPDL deflection rel. $L_2$ error | [`outputs_generalised/verify_pred_mapdl_id1.png`](outputs_generalised/verify_pred_mapdl_id1.png) |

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
Using raw deflections $[L, q, EI_0, w_0 \dots w_7]$ forces a neural network to spend capacity re-learning the scaling law $w \propto qL^4 / EI_0$. Instead, we compute the **exact analytical healthy beam deflection** at every sensor location $\xi_i$:

$$w_{\text{healthy}}(\xi_i) = \frac{q L^4}{24 EI_0}\left(\xi_i^4 - 2\xi_i^3 + \xi_i\right)$$

and normalize by the healthy midspan maximum deflection:

$$w_{\text{healthy, max}} = \frac{5 q L^4}{384 EI_0}$$

This yields two physics-guided dimensionless feature sets across all $8$ interior sensors ($\xi_i \in [0.10, 0.90]$):
* **Normalized deflection:** $\hat{w}_i = \dfrac{w_{\text{noisy}, i}}{w_{\text{healthy, max}}}$
* **Dimensionless crack residual:** $\Delta w_i = \dfrac{w_{\text{noisy}, i} - w_{\text{healthy}, i}}{w_{\text{healthy, max}}}$

Combined with the beam scale parameters $[L, q, EI_0]$, the model receives **19 input features**.

---

## 2. Dataset Generation, Preprocessing & Solver Verification

### Synthetic Dataset & Preprocessing ([`data/data_generation.cpp`](data/data_generation.cpp), [`model/preprocess.py`](model/preprocess.py))
* **FEM Solver:** Custom C++ Hermite cubic Euler–Bernoulli FEM (`60` elements per beam).
* **Dataset Size:** `1,200` beams (`360` healthy / `30.00%`, `840` cracked / `70.00%`), sampled across $L \in [2.0, 6.0]\text{ m}$, $q \in [0.5, 3.0]$, $EI_0 \in [5.0, 15.0]$, $\xi_c \in [0.15, 0.85]$, $d \in [0.10, 0.70]$, and $\sigma \in [0.02, 0.06]$.
* **Sensor Noise:** $8$ evenly spaced interior sensors corrupted with Gaussian noise ($\sigma_{\text{noise}} = 0.5\%$ of $w_{\max}$).
* **Stratified Split (`70 / 15 / 15`):**
  * **Train:** `840` beams (`70.00%` cracked) → `data/processed/train.csv`
  * **Validation:** `180` beams (`70.00%` cracked) → `data/processed/val.csv`
  * **Test (Unseen):** `180` beams (`70.00%` cracked) → `data/processed/test.csv`
* **Leakage Prevention:** `StandardScaler` is fit **strictly on `train.csv`**, saved to [`outputs_generalised/scaler.joblib`](outputs_generalised/scaler.joblib), and applied consistently to `val.csv`, `test.csv`, and single-beam inference.
* **Parameter-Space VTK Exports:** Preprocessing exports 3D crack-parameter point clouds (`(x_crack_rel, depth, sigma)`) to `outputs_generalised/vtk/{train,val,test}_pointcloud.vtk` for ParaView inspection.

### PyMAPDL Solver Verification ([`ansys/verify_beam_pymapdl.py`](ansys/verify_beam_pymapdl.py))
To validate the custom C++ FEM ground truth before training, 5 deterministic beams (2 healthy, 3 cracked) were independently solved in **ANSYS MAPDL** using 60 `BEAM188` elements (slender $0.05\text{ m} \times 0.05\text{ m}$ rectangular cross-section with element-wise $E = EI(x_{\text{mid}}) / I$).

| Sample ID | Type | Max Abs Error (m) | Relative $L_2$ Error (%) | Plot |
| :---: | :---: | :---: | :---: | :--- |
| `708` | Healthy | $1.2838 \times 10^{-4}$ | `0.1001%` | [`verify_mapdl_id708_healthy.png`](outputs/verify_mapdl_id708_healthy.png) |
| `119` | Healthy | $2.4046 \times 10^{-5}$ | `0.0492%` | [`verify_mapdl_id119_healthy.png`](outputs/verify_mapdl_id119_healthy.png) |
| `1008` | Cracked | $4.4975 \times 10^{-4}$ | `0.0156%` | [`verify_mapdl_id1008_cracked.png`](outputs/verify_mapdl_id1008_cracked.png) |
| `1171` | Cracked | $4.5501 \times 10^{-5}$ | `0.0282%` | [`verify_mapdl_id1171_cracked.png`](outputs/verify_mapdl_id1171_cracked.png) |
| `45` | Cracked | $6.7041 \times 10^{-5}$ | `0.0540%` | [`verify_mapdl_id45_cracked.png`](outputs/verify_mapdl_id45_cracked.png) |
| **Mean** | **All 5** | — | **0.0494%** | [`outputs/verify_mapdl_summary.csv`](outputs/verify_mapdl_summary.csv) |

| Healthy Verification (`id708`) | Healthy Verification (`id119`) |
| :---: | :---: |
| ![PyMAPDL Verification Sample 708](outputs/verify_mapdl_id708_healthy.png) | ![PyMAPDL Verification Sample 119](outputs/verify_mapdl_id119_healthy.png) |

| Cracked Verification (`id1008`) | Cracked Verification (`id1171`) | Cracked Verification (`id45`) |
| :---: | :---: | :---: |
| ![PyMAPDL Verification Sample 1008](outputs/verify_mapdl_id1008_cracked.png) | ![PyMAPDL Verification Sample 1171](outputs/verify_mapdl_id1171_cracked.png) | ![PyMAPDL Verification Sample 45](outputs/verify_mapdl_id45_cracked.png) |

---

## 3. Model Architecture & Training (`GeneralisedBeamNet`)

Implemented in [`model/train_model.py`](model/train_model.py), a shared MLP backbone feeds two task-specific heads with **physically bounded output activations**:

```text
Input (19 scaled features)
  └─ Linear(19 → 128) → SiLU → Dropout(0.15)
  └─ Linear(128 → 256) → SiLU → Dropout(0.15)
  └─ Linear(256 → 128) → SiLU
  └─ Linear(128 → 64)  → SiLU
       ├─ Classification Head: Linear(64 → 1)  → logit (BCEWithLogitsLoss)
       └─ Regression Head:     Linear(64 → 3)  → [xc, depth, sigma]
            • xc    = sigmoid(raw_0)                  ∈ [0, 1]
            • depth = sigmoid(raw_1)                  ∈ [0, 1]
            • sigma = 0.005 + 0.145 * sigmoid(raw_2)  ∈ [0.005, 0.15]
```

* **Multi-Task Loss:** $\mathcal{L} = \mathcal{L}_{\text{BCE}} + 15.0\,\mathcal{L}_{\text{SmoothL1, masked}}$ (regression loss masked by `is_cracked` so healthy beams only supervise the classification head).
* **Optimization:** `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), `CosineAnnealingLR` (`T_max = 500`), early stopping (`patience = 40`), best checkpoint saved to [`outputs_generalised/best_generalised_net.pt`](outputs_generalised/best_generalised_net.pt).

![Generalised Multi-Task Model Loss History](outputs_generalised/generalised_loss_history.png)

---

## 4. Unseen Test Set Evaluation & Diagnostics

Evaluated on all **180 unseen test beams** (`126` cracked, `54` healthy) via [`model/train_model.py`](model/train_model.py) and [`prediction_on_test.py`](prediction_on_test.py):

* **Confusion Matrix:** `TN = 53`, `FP = 1`, `FN = 1`, `TP = 125`
* **Classification:** Accuracy = **98.89%** | Precision = **99.21%** | Recall = **99.21%** | F1 = **99.21%**
* **Regression Parity (126 cracked test beams):**
  * Crack Location ($x_c / L$) MAE: **4.55%** of beam length
  * Crack Depth ($d$) MAE: **5.90%**
  * Crack Width ($\sigma$) MAE: **0.96%** of beam length
* **Outputs:** Predictions saved to [`outputs_generalised/test_predictions.csv`](outputs_generalised/test_predictions.csv), along with ParaView error-vector point clouds (`test_true_cracks.vtk`, `test_pred_cracks.vtk`, `test_true_vs_pred_lines.vtk` in `outputs_generalised/vtk/`).

| Crack Localization Parity ($x_c / L$) | Crack Depth Parity ($d$) | Crack Width Parity ($\sigma$) |
| :---: | :---: | :---: |
| ![Test Set Crack Localization Parity](outputs_generalised/test_xc_parity.png) | ![Test Set Crack Depth Parity](outputs_generalised/test_depth_parity.png) | ![Test Set Crack Width Parity](outputs_generalised/test_sigma_parity.png) |

---

## 5. Final Validation & Verification on Samples ID `0` and ID `1`

Single-beam inference ([`model/inference.py`](model/inference.py)) was executed on two representative samples—one cracked beam (**ID `0`**) and one unseen test-set healthy beam (**ID `1`**)—followed by independent ANSYS MAPDL verification ([`model/verification_of_inference.py`](model/verification_of_inference.py)) and 3D ParaView visualization (`results/`).

### Sample ID `0` — Cracked Beam (`L = 2.778 m`, `q = 1.528`, `EI0 = 11.995`)
* **Detection:** Crack probability **`100.00%`** → Predicted **`CRACKED`** (True: **`CRACKED`**)
* **PyMAPDL Deflection Verification (`outputs_generalised/verify_pred_mapdl_id0.png`):** Re-solving the beam in ANSYS `BEAM188` with the **predicted** crack profile vs. the **true** crack profile yields a relative $L_2$ deflection discrepancy of **`0.4158%`**.

| Parameter | True | Predicted | Absolute Error |
| :--- | :---: | :---: | :---: |
| **Crack Location ($x_c / L$)** | `0.2469` | `0.3170` | `0.0702` |
| **Crack Depth ($d$)** | `0.1797` | `0.2158` | `0.0361` |
| **Crack Width ($\sigma$)** | `0.0588` | `0.0373` | `0.0214` |

### Sample ID `1` — Healthy Beam (`L = 2.375 m`, `q = 0.957`, `EI0 = 14.346`, Unseen Test Split)
* **Detection:** Crack probability **`0.86%`** → Predicted **`HEALTHY`** (True: **`HEALTHY`**); crack parameters cleanly gated to `0.0000`.
* **PyMAPDL Deflection Verification (`outputs_generalised/verify_pred_mapdl_id1.png`):** Solving the predicted healthy beam in ANSYS `BEAM188` vs. exact analytical Euler–Bernoulli theory yields a relative $L_2$ deflection discrepancy of **`0.0713%`**.

| PyMAPDL Verification — Sample ID `0` (Cracked) | PyMAPDL Verification — Sample ID `1` (Healthy) |
| :---: | :---: |
| ![PyMAPDL Verification Sample ID 0](outputs_generalised/verify_pred_mapdl_id0.png) | ![PyMAPDL Verification Sample ID 1](outputs_generalised/verify_pred_mapdl_id1.png) |

### 3D ParaView Point-Cloud Visualizations ([`results/`](results))
The 3D beam point clouds (`outputs_generalised/vtk/beam_3d_cracked_id0.vtk` and `beam_3d_healthy_id1.vtk`) render deflected geometry alongside local stiffness $EI_{\text{pred}}(x)$ and damage percentage:

| Sample ID `0` (Cracked) — Deflection ($w$) | Sample ID `0` (Cracked) — Predicted $EI(x)$ | Sample ID `0` (Cracked) — Damage (%) |
| :---: | :---: | :---: |
| ![Sample ID 0 3D Deflection](results/deflection_id0.png) | ![Sample ID 0 3D Predicted EI](results/Ei_prediction_id0.png) | ![Sample ID 0 3D Damage Percentage](results/damage_pct_id0.png) |

| Sample ID `1` (Healthy) — Deflection ($w$) | Sample ID `1` (Healthy) — Damage (%) |
| :---: | :---: |
| ![Sample ID 1 3D Deflection](results/defelction_id1.png) | ![Sample ID 1 3D Damage Percentage](results/damage_pct_id1.png) |

---

## 6. Repository Structure & Reproduction Pipeline

```text
structural_health_monitoring_pinn/
├── ansys/
│   └── verify_beam_pymapdl.py          # 5-sample C++ FEM vs. ANSYS BEAM188 solver check
├── data/
│   ├── data_generation.cpp             # C++ Euler-Bernoulli FEM dataset generator (1,200 beams)
│   ├── dataset_samples.csv             # Beam metadata & ground-truth crack parameters
│   ├── dataset_sensors.csv             # 8 noisy deflection measurements per beam
│   ├── dataset_truth.csv               # Full 61-node true deflection & EI(x) profiles
│   └── processed/                      # Stratified train/val/test CSVs & feature_cols.json
├── model/
│   ├── preprocess.py                   # Dimensionless residual features, scaling, split VTKs
│   ├── train_model.py                  # Multi-task training, loss & parity diagnostics
│   ├── inference.py                    # Single-beam prediction & 3D beam VTK export (IDs 0 & 1)
│   └── verification_of_inference.py    # ANSYS MAPDL verification of ID 0 & ID 1 predictions
├── outputs/                            # 5-sample PyMAPDL solver verification plots & CSV
├── outputs_generalised/                # Checkpoint, scaler, training/test plots, MAPDL verification, VTKs
├── results/                            # Rendered 3D ParaView screenshots for ID 0 & ID 1
└── prediction_on_test.py               # Unseen test inference, test_predictions.csv & error-vector VTKs
```

### Run End-to-End

```bash
# 1. Generate synthetic FEM dataset (optional; CSVs already included in data/)
g++ -O2 -std=c++17 data/data_generation.cpp -o data_generation.exe
./data_generation.exe

# 2. Verify C++ FEM solver against ANSYS MAPDL (5 samples -> outputs/)
python ansys/verify_beam_pymapdl.py

# 3. Preprocess features, fit train-only scaler, and export split VTKs
python model/preprocess.py

# 4. Train multi-task model & generate loss/parity diagnostics (-> outputs_generalised/)
python model/train_model.py

# 5. Evaluate unseen test set & export ParaView error vectors
python prediction_on_test.py

# 6. Run single-beam inference & 3D VTK export for Sample IDs 0 and 1
python model/inference.py

# 7. Verify ID 0 and ID 1 predictions in ANSYS MAPDL
python model/verification_of_inference.py
```
