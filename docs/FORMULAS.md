# Mathematical Formulas / 数学公式推导

> Complete mathematical formulation of the Dual-Mode D²NN OAM Computing Suite.

## 1. OAM Vortex Beam Input / OAM 涡旋光束输入

The input plane generates a Laguerre-Gaussian-like vortex beam carrying topological charge $l$:

$$E_{in}(r, \theta; l) = A(r) \cdot \exp(i\, l\, \theta)$$

$$A(r) = \exp\!\left(-\frac{r^2}{w_0^2}\right), \quad w_0 = \frac{N \cdot dx}{4}$$

where:
- $l \in \mathbb{Z}$ — topological charge, serves as the **physical key**
- $r, \theta$ — polar coordinates on the $N \times N$ grid
- $w_0$ — beam waist (default: $w_0 = 256 \times 10\mu m / 4 = 640\,\mu m$)
- $N = 256$ — grid size; $dx = 10\,\mu m$ — pixel pitch

### Decoy Channel Encoder / 诱饵信道编码器 (3D only)

To break the conjugate symmetry between $l = +3$ and $l = -3$ (which would produce mirror-symmetric reconstructions), the decoy beam is multiplied by a random phase encoder:

$$E_{decoy} = E_{in}(r, \theta; l=-3) \cdot \exp\!\left(i\, \varphi_{enc}(x, y)\right)$$

where $\varphi_{enc} \sim \mathcal{U}(-0.8, 0.8)$ rad is a fixed random pattern (seed=2024).

---

## 2. Angular Spectrum Method (ASM) / 角谱传播

Free-space propagation over distance $d$ is computed in the spatial-frequency domain:

$$E(x, y, d) = \mathcal{F}^{-1}\!\left\{\mathcal{F}\!\left\{E(x, y, 0)\right\} \cdot H(f_x, f_y; d)\right\}$$

### Transfer Function / 传递函数

$$H(f_x, f_y; d) = \exp\!\left(i\, k\, d\, \sqrt{1 - \lambda^2(f_x^2 + f_y^2)}\right)$$

where:
- $k = 2\pi / \lambda$ — wavenumber
- $\lambda = 532\,\text{nm}$ — wavelength (green light)
- $f_x, f_y$ — spatial frequencies corresponding to grid coordinates

### Evanescent Wave Truncation / 倏逝波截断

When $\lambda^2(f_x^2 + f_y^2) > 1$, the square root becomes imaginary (evanescent region). These components are truncated to zero to ensure numerical stability:

$$H(f_x, f_y; d) = \begin{cases}
\exp\!\left(i\, k\, d\, \sqrt{1 - \lambda^2(f_x^2 + f_y^2)}\right) & \text{if } \lambda^2(f_x^2 + f_y^2) \le 1 \\
0 & \text{otherwise}
\end{cases}$$

---

## 3. D²NN Layer Architecture / D²NN 层结构

Each layer applies a learnable phase mask followed by ASM propagation:

$$E_{n+1}(x, y) = \text{ASM}\!\left(E_n(x, y) \cdot \exp\!\left(i\, \varphi_n(x, y)\right),\ d_n\right)$$

where $\varphi_n \in [-\pi, \pi]$ is the $n$-th learnable phase mask.

### Layer Spacing / 层间距

**2D Baseline** (uniform):
$$d_n = 10\,\text{mm}, \quad n = 1, 2, \ldots, 5$$

**3D Crypto** (Fresnel-scaled):
$$d_n = d_{base} \cdot \alpha^n, \quad d_{base} = 8\,\text{mm},\ \alpha = 1.15$$

yielding:
| $n$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| $d_n$ (mm) | 8.00 | 9.20 | 10.58 | 12.17 | 13.99 | 16.09 | 18.50 |

The non-uniform spacing enhances 3D diffraction diversity, providing richer spatial frequency mixing per layer.

---

## 4. Multi-Plane Output / 多平面输出

After the final D²NN layer, the field is propagated to multiple output planes:

**2D Baseline** (single plane):
$$\mathcal{P}_1 = \text{ASM}(E_{final},\ d_1 = 10\,\text{mm})$$

**3D Crypto** (three planes):
$$\mathcal{P}_j = \text{ASM}(E_{final},\ d_j), \quad d_1 = 10\,\text{mm},\ d_2 = 20\,\text{mm},\ d_3 = 30\,\text{mm}$$

---

## 5. Loss Functions / 损失函数

### 5.1 Reconstruction Loss / 重建损失

$$L_{key} = \alpha \cdot \text{MSE}(I_{key}^{(d_1)}, A) + (1-\alpha) \cdot \gamma \cdot \text{SSIM}_{loss}(I_{key}^{(d_1)}, A)$$

where $\alpha = 0.5$, $\gamma$ is annealed (0 in Stage 1, 0.2 in Stage 2+), and

$$\text{SSIM}_{loss}(x, y) = 1 - \text{SSIM}(x, y)$$

### 5.2 Speckle Plane Loss / 散斑平面约束

For planes that should produce fully-developed speckle:

$$L_{speckle} = |\rho(I, A)| + |\rho(I, B)| + (C - 1)^2 + w_{tv} \cdot \text{TV}_{low}(I)$$

where:
- $\rho$ — Pearson correlation coefficient
- $C = \sigma_I / \mu_I$ — speckle contrast (ideal: $C \to 1$)
- $\text{TV}_{low}$ — low-frequency total variation (suppresses structure)

### 5.3 Cross-Decorrelation / 交叉去相关 (3D only)

$$L_{cross} = |\rho(I_{key}^{(d_1)}, B)| + |\rho(I_{dec}^{(d_2)}, A)|$$

### 5.4 Spatial Orthogonality / 空间正交化 (3D only)

$$L_{orth} = |\rho(I_{key}^{(d_1)}, I_{dec}^{(d_2)})|$$

### 5.5 Phase Smoothness TV / 相位平滑正则

$$L_{ptv} = \sum_{n=1}^{N_{layers}} \left[\text{mean}\!\left(\left|\frac{\partial \varphi_n}{\partial x}\right|\right) + \text{mean}\!\left(\left|\frac{\partial \varphi_n}{\partial y}\right|\right)\right]$$

### 5.6 Soft Quantization Loss / 软量化损失

$$L_{quant} = \sum_{n} \text{mean}\!\left(\sin^2\!\left(\frac{L}{2}\, \varphi_n\right)\right), \quad L = 8$$

This drives continuous phases toward discrete levels $\varphi \in \{0, \pi/4, \pi/2, \ldots, 7\pi/4\}$.

### 5.7 Consistency Loss / 一致性损失 (anti-blur)

$$L_{consist} = \text{MSE}(I_{jittered},\ I_{clean}.\text{detach}())$$

### 5.8 Total Loss / 总损失

**2D Baseline**:
$$\mathcal{L} = w_k L_{key} + \beta w_s L_{speckle} + \lambda_{anchor} L_{anchor} + \lambda_{ptv} L_{ptv} + \lambda_{quant} L_{quant}$$

**3D Crypto**:
$$\mathcal{L} = w_k L_{key} + w_d L_{decoy} + \beta w_s L_{speckle} + \delta L_{cross} + \lambda_{anchor} L_{anchor} + \lambda_{orth} L_{orth} + \lambda_{ptv} L_{ptv} + \lambda_{quant} L_{quant}$$

---

## 6. STE Hard Quantization / STE 直通估计器硬量化 (3D only)

During the final 100 training steps, the forward pass uses discrete phase levels while gradients pass through identically:

$$\varphi_q = Q(\varphi) + (\varphi - \text{sg}(\varphi))$$

where:
- $Q(\varphi) = \text{round}(\varphi / \Delta) \cdot \Delta$ — hard quantization, $\Delta = 2\pi/L = \pi/4$
- $\text{sg}(\cdot)$ — stop-gradient operator
- **Forward**: $\varphi_q = Q(\varphi) + 0 = Q(\varphi)$ (fully discrete)
- **Backward**: $\frac{\partial \varphi_q}{\partial \varphi} = 0 + 1 - 0 = 1$ (gradient identity)

This achieves **zero-degradation transition** from training to physical SLM deployment.

---

## 7. Magnitude-based Gradient Balancer / 绝对值梯度均衡 (3D only)

Based on loss-magnitude EMA tracking:

$$\text{EMA}_k^{(t)} = (1 - \alpha_{ema})\, \text{EMA}_k^{(t-1)} + \alpha_{ema} \cdot \max(L_k^{(t)}, 10^{-4})$$

$$r_{mag} = \frac{\text{EMA}_d}{\text{EMA}_k + 10^{-8}}$$

Trend ratio (auxiliary signal):

$$r_{trend} = \frac{\text{EMA}_d^{(t)} / \text{EMA}_d^{(t-1)}}{\text{EMA}_k^{(t)} / \text{EMA}_k^{(t-1)}}$$

Blended and clamped:

$$r = (1 - \beta_{trend})\, r_{mag} + \beta_{trend}\, r_{trend}, \quad r \in [1/r_{max}, r_{max}]$$

Normalized weights ($w_k + w_d = 2$):

$$w_k = \frac{2}{1 + r}, \quad w_d = \frac{2r}{1 + r}$$

Final modulation (geometric mean with EMA-based weights):

$$w_k^{final} = \sqrt{w_k^{EMA} \cdot w_k^{GB}}, \quad w_d^{final} = \sqrt{w_d^{EMA} \cdot w_d^{GB}}$$

---

## 8. Learning Rate Warm Restart / 学习率热启动

At each stage transition (step $s$), a 30-step linear warm-up is applied, followed by cosine annealing:

**Warm-up** ($s \le t < s + 30$):
$$\text{LR}(t) = \text{LR}_{low} + \frac{t - s}{30} \cdot (\text{LR}_{high} - \text{LR}_{low})$$

**Cosine annealing** ($t \ge s + 30$):
$$\text{LR}(t) = \text{LR}_{end} + \frac{1}{2}(\text{LR}_{high} - \text{LR}_{end})\left(1 + \cos\!\left(\pi \cdot \frac{t - s - 30}{T_{cosine}}\right)\right)$$

where $T_{cosine} = (s_{next} - s) - 30$.

---

## 9. Metrics / 评估指标

### Pearson Correlation / 皮尔逊相关系数

$$\rho(a, b) = \frac{\sum (a - \bar{a})(b - \bar{b})}{\sqrt{\sum (a - \bar{a})^2 \cdot \sum (b - \bar{b})^2 + 10^{-12}}}$$

### Speckle Contrast / 散斑对比度

$$C = \frac{\sigma_I}{\mu_I + 10^{-6}}$$

Ideal fully-developed speckle: $C \to 1$ (Rayleigh statistics).
