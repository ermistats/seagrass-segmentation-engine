# Satellite: canopy and visibility at 10 m

`posimap.satellite` estimates two numbers for every 10 m cell of Sentinel-2 over water:

- **visible share** $v$: the part of the seabed that can be seen from above,
- **canopy share** $m$: the part of the visible seabed that is seagrass canopy.

It learns from the drone maps, needs no account for the images, and works in any UTM zone.

![Composite, prediction for a flight that was held out, and drone map](../benchmarks/satellite/fig1_maps.png)

## Use

```bash
posimap satellite scenes --bbox 26.96 37.75 27.05 37.80 --start 2026-09-15 --end 2026-12-20
posimap satellite map    --bbox 26.96 37.75 27.05 37.80 --start 2026-09-15 --end 2026-12-20 --out samos.tif
```

```python
from posimap.satellite import map_area

res = map_area((26.96, 37.75, 27.05, 37.80), "2026-09-15", "2026-12-20", "samos.tif")
res.area_ha()  # water, visible seabed and canopy in hectares
```

The GeoTIFF has three bands: canopy share (no data where the seabed is not visible), visible share, and the number of overpasses in the median. The identifiers of the scenes and the hash of the model are in its tags.

## 1. Images

**Search.** Sentinel-2 L2A as cloud-optimised GeoTIFF, from the STAC catalogue Earth Search. Tiles of one overpass are joined. Only the blocks that touch the window are read, in three steps: the scene classification of a shortlist, the near infrared of the clearest ones, the visible bands of those that are used.

**Scale.** Since processing baseline 04.00 the files hold $DN = 10^4\rho + 1000$. The two collections of the catalogue differ, and the difference decides whether water can be studied at all. Median over the same window of 9 x 10 km (land and sea) on 5 October 2026:

| Collection | Blue | Red | Near infrared | Offset in the metadata | Offset to apply |
|---|---|---|---|---|---|
| `sentinel-2-c1-l2a` | 1039 | 967 | 979 | -0.1 | -0.1 |
| `sentinel-2-l2a` | 39 | 1 | 1 | -0.1 | none, already applied |

In the second collection values below zero are cut to 1, so red and near infrared over water are lost, and applying the offset of the metadata would shift every reflectance by -0.1. The module uses the first collection and resolves the rule per scene (`stac.resolve_scaling`).

**Screening.** Cells of cloud, cloud shadow and cirrus are removed, clouds with a border of 30 m. Overpasses are ranked by the 90th percentile of the near infrared over water, which rises with sun glint. The 8 calmest are used.

## 2. From reflectance to a signal of the seabed

For band $k$ of one overpass:

$$ a_k = \rho_k - q_k\,(A_k - A_k^{deep}), \qquad r_k = a_k - b_k\,\big(a_{nir} - m_{nir}\big)_{[p_1,\,p_{99}]}, \qquad d_k = r_k - \operatorname{med}_{deep}(r_k) $$

and $D_k$ is the median of $d_k$ over the overpasses.

**Land adjacency, $q_k$.** The atmospheric correction removes light scattered from the surroundings. Next to bright land it removes too much. On Samos the near infrared of water 80 to 400 m from land was 0.005 lower than offshore, and it followed $A_k$, the mean of the band within 1 km (R² up to 0.59 in a single overpass; windows of 0.5 and 1.5 km fitted less well). $q_k \le 0$ is the slope of the lower envelope: water at least 150 m from land is split into 15 classes of $A_k$, and the 20 % quantile of each class is regressed on $A_k$, because the seabed can only add light. No labels are used.

**Glint, $b_k$.** Slope of the band on the near infrared over deep water of the same overpass (Hedley et al. 2005), limited to 0 to 1.5, and 0 when the near infrared explains less than 5 % of the variance. The correction is limited to the range seen over deep water, so that bright shallow seabed is not darkened.

**Deep water** is the darker half (green band) of the water at least 500 m from land, or of the farthest tenth where the window has too little of it.

## 3. Predictors

With depth $z$ and attenuation $K_k$, $D_k \approx (\rho_{bottom} - \rho_{deep})\,e^{-2K_k z}$. The transform $L_k = \operatorname{asinh}(D_k/s_k)$, $s_k \approx$ 0.002, is a logarithm for bright seabed and stays defined at and below zero.

- **spectral (12)**: $D_k$, $L_k$, $L_B - L_G$, $L_G - L_R$, and the depth-invariant indices $L_i - (K_i/K_j)L_j$ (Lyzenga 1978) with fixed ratios 0.60 (blue/green) and 0.18 (green/red);
- **context (17)**: the cell against the mean, the spread and the brightest water in windows of 30, 50 and 210 m;
- **ratio (29)**: the cell between a dark and a bright reference of its own coast,

$$ R_k(h) = \frac{D_k - dark_k}{\max_{h}\,\overline{D_k - dark_k} + 0.002}, $$

  where $dark_k$ is the 10th percentile of water 100 to 400 m from land within 500 m, the bar is a mean of 3 x 3 cells and $h$ a window of 50, 110, 210 or 410 m;
- distance to land, $\log(1 + d/10\,\mathrm{m})$.

The canopy model uses only the ratio set and the distance. Absolute brightness does not travel: cells without canopy were 2.2 times brighter in the green band at the eastern site than at the western one ($D_G$ 0.041 against 0.019), and a model with absolute brightness carried the wrong level across.

## 4. Models

Target and loss: the share itself with the cross-entropy $-[m\log p + (1-m)\log(1-p)]$. Both shipped models are the mean, on the logit scale, of a ridge logistic regression and LightGBM (300 rounds, 12 leaves, at least 60 cells per leaf, $\lambda_2$ = 10, three seeds). Training rows are repeated for 6 further composites of 4 to 7 random overpasses, which shows the model other states of water and sky. The files in `weights/` are LightGBM text and JSON, without pickle.

`SatelliteModel.recalibrate(predicted, observed)` fits an intercept and a slope on the logit scale to a few known cells of a new place.

## 5. Labels

A drone pixel of 0.25 m belongs to the 10 m cell that holds its centre. With $n_k$ pixels of class $k$ (1 canopy, 2 sand, 3 rock with algae, 4 hidden water, 5 thin cover):

$$ v = \frac{n_1+n_2+n_3+n_5}{\sum_{k=1}^{5} n_k}, \qquad m = \frac{n_1}{n_1+n_2+n_3+n_5}. $$

A cell needs at least 50 % classified pixels and at most 5 % land, and $m$ needs visible seabed on at least 50 % of the cell. Six flights give 11,662 cells for $v$ and 4,965 for $m$. A cell seen by two flights counts once. The mosaics were moved by their published offsets and by a common 5 m east and 2.5 m south, estimated from the shoreline in the near infrared.

## 6. Tests

The rules were written before any model was fitted: [`PROTOCOL.md`](../benchmarks/satellite/PROTOCOL.md). Changes made later are listed in its section 8. All numbers are in [`results.json`](../benchmarks/satellite/results.json).

### Samos: agreement with the drone map

| Test | What is new to the model | Canopy above half: balanced accuracy | R² of the share | Spearman | ROC area | Visible seabed: balanced accuracy |
|---|---|---|---|---|---|---|
| 150 m blocks, 5 folds | the block | 80.4 % [77.8, 82.6] | 0.56 [0.51, 0.61] | 0.75 | 0.89 | 94.7 % [93.2, 96.1] |
| Leave one flight out | the flight, with a gap of 50 m | 78.0 % [75.2, 80.4] | 0.47 [0.40, 0.53] | 0.68 | 0.86 | 94.0 % [92.5, 95.5] |
| Leave one site out | the coast, 4.5 km away | 70.0 % [65.6, 74.2] | 0.26 [0.13, 0.37] | 0.54 | 0.79 | 92.2 % [90.2, 93.9] |

Frozen recipe; 4,965 cells for canopy and 11,662 for visibility; 95 % intervals from 1,000 draws of 150 m blocks. Canopy area from the leave-one-flight-out predictions: 22.2 ha against 23.0 ha in the drone map.

- **The recipe was chosen with these tests.** The first version, with the selection fixed in advance inside each training set, reached 60.6 % [55.9, 65.1] on a new coast. The adjacency correction gave 61.7 %, and with the position of the images and the wider list of candidates 63.0 % [58.5, 67.0]. The original rule compares flights of one coast and cannot see that absolute brightness fails on the next, so it did not pick the ratio features. The frozen recipe is the candidate that transfers best between the two sites, and 70.0 % is therefore a development result. The field points below are the independent test.
- **Order is kept, level is not.** Within a coast that the model has not seen the ROC area is 0.85 (west) and 0.82 (east), but shares come out 0.09 too high in the west and 0.16 too low in the east. An intercept and a slope from 20 known cells per site raise the balanced accuracy from 70.0 to 73.8 % (mean of 200 random draws, exploratory).
- **Compared with the earlier attempt** (two flights, December 2026), with the same two flights and the present labels: 84.8 % agreement in 150 m blocks (before: 77.9 %), and 79.3 and 75.1 % from one bay to the other (before: 69 to 73 %).
- Without the two position corrections the recipe gives 65.9 % on a new coast and 76.7 % on a new flight.

![Predicted against drone share](../benchmarks/satellite/fig2_share.png)

*Predicted against drone share. Blue: distribution of the predictions in each column. Orange: median and middle half.*

### Outside Samos: field points

The frozen model (SHA-256 `90bbe8c8…`, point threshold 0.51 from Samos) was run once on points surveyed in the water by iSea in three areas of Greece, 365 to 550 km west of the training sites. A 10 m cell is positive when *Posidonia oceanica* was recorded in it and negative when another bottom was recorded. Main result: cells in which the model says that the seabed is visible.

| Area | Points | Cells in water | Called visible | *Posidonia* among them | Balanced accuracy | Precision | Recall | F1 | ROC area |
|---|---|---|---|---|---|---|---|---|---|
| Xiromero | 185 | 162 | 117 (72 %) | 43 | 72.0 % [62.2, 80.0]* | 0.57 | 0.79 | 0.66 | 0.79 [0.67, 0.88]* |
| Kythros | 141 | 119 | 36 (30 %) | 18 | 50.0 % [32.7, 65.9]* | 0.50 | 0.56 | 0.53 | 0.62 [0.42, 0.81]* |
| Argolic Gulf | 206 | 161 | 159 (99 %) | 16 | 58.3 % [39.6, 69.3] | 0.19 | 0.31 | 0.24 | 0.68 [0.44, 0.78] |
| **All three** | 532 | 442 | 312 (71 %) | 77 | **69.7 % [60.6, 74.5]** | 0.46 | 0.64 | 0.54 | 0.77 [0.70, 0.82] |

95 % intervals from groups of points within 300 m; * from 150 m blocks, because the area has fewer than 8 groups. With all 442 cells in water: 76.6 % [68.7, 79.1], ROC area 0.85 [0.77, 0.87]. Left out: 35 points on land or shore cells of the satellite mask, 27 without a usable bottom, 18 at limits of a meadow, 6 in cells whose points disagree.

![Balanced accuracy of every test, and what is called canopy at the field points](../benchmarks/satellite/fig3_tests.png)

- **It works on one coast of three.** Xiromero is as good as a new coast on Samos. Kythros is at chance, and in the Argolic Gulf the interval includes chance. The pooled value also gains from the different share of *Posidonia* in the three areas, so the rows per area are the better guide.
- **Sand is safe, other dark cover is not.** Canopy was called at 12 of 96 cells of sand, mud or pebbles and at 16 of 76 cells of rock, but at 12 of 21 cells of dead matte and 17 of 42 cells of *Cymodocea nodosa*. The model finds dark cover with the look of canopy. It does not tell species apart.
- **Depth** (385 of the 442 cells have one). Agreement in visible cells is 93 % above 5 m (69 cells, all but one visible), 70 % from 5 to 10 m and 67 % from 10 to 15 m. Below 15 m the model calls 19 % of the cells visible, and there its canopy share should not be used.
- **Distance to land** (exploratory). Beyond 30 m from land the balanced accuracy is 76 % (191 cells, ROC area 0.83), within 30 m it is 61 % (121 cells, 0.70). Cells at the shore mix land, surf and seabed, and 32 of the 36 visible cells of Kythros lie there.
- **The recipe does not matter here** (exploratory). Twelve other recipes from the list, fitted on the same six flights, give 67 to 71 % on the same cells. The advantage of the ratio features on Samos is not seen again on the field points. More training coasts are more likely to help than another recipe.

## 7. Limits

- The training labels are drone maps of two sites on one island in one season, made from imagery. They show canopy, not species. Species was recorded only at the field points.
- The published field tables hold no survey date. The images are from the autumns 2023 to 2025.
- The recipe was chosen with the site test on Samos, so 70.0 % there is optimistic. The field points were used once, for the numbers above.
- One cell is 100 m². On steep coasts the visible zone is 3 to 6 cells wide, and most cells are mixed.
- For a map of a new coast: use the calm season, mask the first 30 m from land and depths beyond 15 m where a depth chart exists, and check some places in the field.

## 8. Run again

The steps are in `benchmarks/satellite/`, in order. The drone maps come from the data deposit (`POSIMAP_DRONE_MAPS` sets the folder).

```bash
python s1_fetch_samos.py       # images of Samos, 120 MB in the cache
python s0_position.py          # offset between orthophoto and Sentinel-2
python s2_table.py             # labels and predictors (--as-mapped: without position corrections)
python s3_samos.py             # nested tests, 7 minutes with 5 processes
python s4_freeze.py            # choose, fit and save the model
python s5_fetch_external.py    # field points and their images
python s6_external.py          # the test on the field points
python s7_recipe.py; python s10_exploratory.py; python s9_results.py; python s8_figures.py
```

Tests without a network: `pytest tests/satellite`. With it: `pytest tests/satellite -m network`.

## Credits

Contains modified Copernicus Sentinel data 2023 to 2026, read through Earth Search (Element 84). Field points: iSea, Zenodo records [13868872](https://doi.org/10.5281/zenodo.13868872) (Xiromero), [14998786](https://doi.org/10.5281/zenodo.14998786) (Kythros) and [18842147](https://doi.org/10.5281/zenodo.18842147) (Argolic Gulf). The record pages state CC BY 4.0, the PDF descriptions inside them CC BY-NC-ND 4.0. The points are therefore not part of this repository; only counts and scores are given.

- Hedley, J. D., Harborne, A. R., Mumby, P. J. (2005). Simple and robust removal of sun glint for mapping shallow-water benthos. *International Journal of Remote Sensing* 26, 2107-2112.
- Lyzenga, D. R. (1978). Passive remote sensing techniques for mapping water depth and bottom features. *Applied Optics* 17, 379-383.
