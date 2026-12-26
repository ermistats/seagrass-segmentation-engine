# The engine

Everything runs on a grid of 0.25 m. A pixel is described by its colour, its contrast with the neighbourhood and its texture; a network adds the shape and the setting of the patch it lies in. Two models of different kind vote, the vote is calibrated, and a few clicks of a user can correct it.

```mermaid
flowchart LR
  M[Mosaic<br/>any CRS, any resolution] --> G[0.25 m grid<br/>area average, UTM]
  G --> N[Network<br/>ResNet-18 U-Net]
  N -- land --> S[Shoreline]
  G --> F[35 predictors]
  S --> F
  F --> T[Boosted trees]
  N -- five water classes --> C[Product of experts<br/>and temperature]
  T --> C
  C --> A[Correction from clicks]
  A --> P[Smoothing, sieve,<br/>areas with bounds]
  A -. uncertain places .-> U[User]
  U -. labels .-> A
```

## 1. Classes

Canopy, sand, rock with algae, hidden water (the seabed cannot be seen), and thin or indistinct cover. *Hidden* is a class of its own: a dark pixel of deep or shaded water is neither canopy nor bare seabed, and it is reported as unknown.

## 2. Grid

A mosaic is warped to the UTM zone of its centre and averaged over 0.25 m cells. Averaging, not interpolation, keeps the noise of the finer image out of the texture predictors. Valid pixels are eroded by one cell, so that seams with the empty background do not count as texture.

## 3. Trees

Let $I_b$ be a band and $L_b = \log(I_b + 4)$. In shallow water the recorded radiance is close to

$$ I_b \approx E\,\big( r_b\, e^{-2 k_b z} + w_b \big), $$

with illumination $E$, bottom reflectance $r_b$, attenuation $k_b$, depth $z$ and light scattered by the water $w_b$. In the logarithm the illumination is a constant shared by all bands, so it cancels in $L_G - L_B$ and $L_R - L_G$ and in every difference between a pixel and its neighbourhood. The 35 predictors follow from this:

- **colour (15)**: water-only Gaussian means of $L_R, L_G, L_B$ and of the two log ratios at $\sigma$ = 0.3, 1 and 3 m;
- **contrast (16)**: distance of $L_b$ from the local 10th and 90th percentiles in windows of 21 and 61 m, and the range between them. The percentiles come from a 33-level cumulative histogram with box filters, so the cost does not depend on the window;
- **texture (4)**: standard deviation of $L_G$ over 1.25, 3.25 and 10.25 m, and the mean absolute high-pass response over 5.25 m.

Distance from the shoreline is left out on purpose: a map that is analysed by distance must not have used it.

The model is LightGBM, multiclass, 220 rounds, 31 leaves, learning rate 0.08, $\lambda_2 = 5$, 60 % of the predictors per tree and 70 % of the rows per round. A class with $n_c$ pixels has pixel weight $\propto n_c^{-1/2}$, half way between equal pixels and equal classes.

**Transfer to a new scene.** Two changes separate this model from one that is trained for a single flight.

*Centring.* The 15 colour predictors are taken relative to the median of the scene, which needs no labels.

*Augmentation in predictor space.* Because the predictors are logarithmic, a change of light is a shift and a change of contrast is a factor. Copies of the training rows are drawn with

$$ L_b \rightarrow L_b + \delta + \delta_b,\qquad \Delta \rightarrow \kappa\,\Delta,\qquad \delta \sim N(0, 0.25^2),\ \delta_b \sim N(0, 0.10^2),\ \log\kappa \sim N(0, 0.2^2), $$

where $\Delta$ stands for the contrast and texture predictors. This simulates other light, camera and water at no cost, without computing a single new image.

## 4. Network

A U-Net with an ImageNet-pretrained ResNet-18 encoder, a light decoder with group normalisation, a full-resolution detail branch of 16 channels, and six outputs: the five water classes and land. 13.1 million parameters, 26 MB in half precision.

**Labels.** Only small discs are labelled, 1.6 % of the water. The loss of a window is

$$ \mathcal{L} = \underset{D}{\mathrm{mean}}\; w_y\,\mathrm{CE}(p, y) \;+\; \alpha\,\underset{M}{\mathrm{mean}}\; w_t\,\mathrm{CE}_{\epsilon}(p, t) \;+\; \beta\,\underset{G}{\mathrm{mean}}\;\mathrm{CE}(p, \text{land}), $$

with $D$ the labelled pixels, $M$ the pixels of a *teacher* map without its borders ($\alpha = 0.4$, label smoothing $\epsilon = 0.1$) and $G$ land ($\beta = 0.2$). The teacher of a scene is the tree map made from the discs of that scene only. It turns points into areas, so the network can learn the shape of beds, and it carries no information on any other scene.

**Windows.** 64 m wide, any rotation, mirrored, scaled by 0.75 to 1.4; three of four are placed around a disc, with classes drawn equally.

**Colour changes.** Gamma, exposure, colour cast, a veil of scattered light ($I \rightarrow (1-a) I + a\,v$, the additive term $w_b$ above), blur and noise, drawn anew for each window. The veil matters most: it is what separates a clear day from a hazy one.

**Batch statistics** of the encoder are frozen at their pretrained values. A handful of scenes that look unlike each other would make running statistics that fit none of them.

**Prediction.** 512-pixel tiles with 128 pixels of overlap, blended with a Hann window, averaged over four mirror images.

## 5. Combination and calibration

$$ p(c \mid x) \propto \Big( p_\text{trees}(c)^{\,1-w}\; p_\text{net}(c)^{\,w} \Big)^{1/T} $$

A geometric mean lets either model veto a class. $w$ and $T$ minimise the log loss on scenes that neither model was trained on. In the benchmark they are chosen at one site and applied to the other.

## 6. Correction from a few labels

The correction is a multinomial logistic model on top of the base probabilities $p_0$ and the standardised predictors $z$,

$$ p(x) = \mathrm{softmax}\big( A \log p_0(x) + B\,z(x) + c \big), \qquad A \sim N(I, \lambda_A^{-1}),\quad B, c \sim N(0, \lambda_B^{-1}). $$

The prior states that the base model is right. Without labels the maximum a posteriori solution is the base model itself; each disc moves it by as much as its evidence supports. All pixels of a disc share one unit of weight, because they are not independent. The problem is convex and is solved with L-BFGS in well under a second for a scene of several million pixels.

**Where to label.** The scene is cut into 10 m cells and scored by mean entropy. Cells are picked greedily; each pick lowers the scores around it with a Gaussian of 30 m, so that the suggestions are uncertain *and* spread out. In the benchmark they are slightly better than random places (0.4 points with 40 labels); their use is mainly to show where the map deserves a look.

## 7. Areas

Patches below 4 m² are merged into their surroundings.

**Glint offshore.** Sun and sky reflected at the edge of a photograph look like pale seabed in deep water. A patch of visible seabed that hidden water cuts off from the coastal zone, farther than 50 m from land and smaller than 0.5 ha, is withdrawn: the map says *not seen* there. The rule only ever removes a claim. A label on the patch brings it back.

 The canopy area is given with bounds: the lower bound is the canopy that is seen, the upper bound adds hidden water and thin cover, where canopy can be neither confirmed nor excluded. The width of the interval is what the image does not show; it is not a statistical error.

## 8. Implementation notes

- PyTorch and LightGBM each ship an OpenMP runtime, and on macOS two of them in one process end in a crash. The network therefore runs in a process of its own (`net_process.py`), which also returns its memory.
- Weights load without executing code (`weights_only=True`; the trees are LightGBM text).
- The refactored predictors are tested to equal those of the program that made the published Samos map (`tests/test_features.py`).
- The web page listens on 127.0.0.1 only and refuses requests with a foreign `Host` or `Origin`.
