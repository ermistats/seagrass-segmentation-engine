# Protocol of the satellite benchmark

Written on 26 December 2026, before any model was fitted and before the field points were opened. At
this time only the titles, licences and short descriptions of the three field records had been read.
Later changes are listed in section 8 with their reason. The text above that section is not edited.

## 1. Question

How well does Sentinel-2 at 10 m give, on a coast that the model has not seen, (a) whether the seabed
is optically visible and (b) the share of the visible seabed that is canopy?

## 2. Unit and labels

- Unit: one 10 m cell of the Sentinel-2 lattice (EPSG:32635 on Samos).
- Source: drone class maps of six flights at 0.25 m. West site: West 1, West 2, West 3. East site:
  East 1, East 2, East 3. The maps come from a classifier whose training labels were assigned from the
  imagery. They were not checked in the water, so on Samos the test measures agreement with the drone map.
- A cell is used when one flight classified at least 50 % of it and at most 5 % of it is land in the
  drone map, and when the satellite water mask calls it water.
- Visible share `v` = pixels of canopy, sand, rock with algae and thin cover / all classified pixels.
- Canopy share `m` = canopy / visible pixels, only where at least 50 % of the cell is visible seabed.
- Classes for the class-based metrics: canopy cell when `m > 0.5`; visible cell when `v > 0.5`.
- A cell photographed by two flights enters once, with the flight that classified the larger part.

## 3. Imagery

- Sentinel-2 L2A, collection `sentinel-2-c1-l2a`, 18 clear overpasses of September to December 2024,
  2025 and 2026 (`config.py`), chosen by date and cloud cover.
- Standard composite: the 8 overpasses with the lowest 90th percentile of the near infrared over water.
- Glint correction, subtraction of deep water and median as in `composite.py`. These steps use no labels.

## 4. Candidate models

Fixed list. Settings are in `model.py` and are not searched further.

| Name | Learner | Features | Training data |
|---|---|---|---|
| `mean` | mean share | none | standard composite |
| `lin_spectral` | ridge logistic regression | spectral | standard composite |
| `lin_shore` | ridge logistic regression | shore | standard composite |
| `gbm_spectral` | boosted trees | spectral | standard composite |
| `gbm_context` | boosted trees | context | standard composite |
| `gbm_shore` | boosted trees | shore | standard composite |
| `gbm_extra` | boosted trees | extra | standard composite |
| `gbm_context_aug` | boosted trees | context | 12 random composites of 4 to 7 overpasses |
| `gbm_shore_aug` | boosted trees | shore | 12 random composites of 4 to 7 overpasses |
| `blend_context_aug` | mean logit of linear and trees | context | 12 random composites of 4 to 7 overpasses |
| `blend_shore_aug` | mean logit of linear and trees | shore | 12 random composites of 4 to 7 overpasses |

Prediction always uses the standard composite.

**Selection is nested.** Inside each training set the candidates are compared by leave-one-flight-out,
with the mean over flights of the root mean square error of the share. The best candidate is fitted on
the training set and applied once to the test set. The headline numbers are those of this procedure.
The score of every candidate on every test set is also given, for information only.

## 5. Tests on Samos

1. **Leave one site out** (main result): train on the west, test on the east, and the reverse. The sites
   are about 3 km apart.
2. **Leave one flight out** (main result): cells that the test flight photographed are never used for
   training, also when another flight gives their label. Training cells within 50 m of a test cell are dropped.
3. **Blocks of 150 m, five folds** (easier): neighbouring blocks are in training. Same block size as the
   earlier two-flight test (77.9 % agreement on "canopy above half"; 69 to 73 % between two bays).

Metrics. Canopy cell and visible cell: balanced accuracy, accuracy, precision, recall, F1, kappa.
Share: R2, Spearman correlation, mean absolute error, root mean square error, bias, and total canopy area.
Main metric: balanced accuracy of "canopy above half", predictions of all folds pooled. Predicted share
above 0.5 counts as canopy; this value is not tuned. Intervals: 95 %, percentile bootstrap, 1,000 draws
of 150 m blocks.

## 6. Frozen model

The selection of section 4 is run once on all six flights (leave one flight out). The winner is fitted on
all cells and saved. Its SHA-256 is written to `results.json` before the field points are predicted.

Point threshold: a field point asks whether canopy is present at a position, not whether it covers half
of a cell. The threshold on the predicted share is the one with the highest balanced accuracy for "a drone
pixel of visible seabed is canopy", from the leave-one-flight-out predictions on Samos. Visible seabed:
predicted visible share of at least 0.5. Neither value is changed after the field points are opened.

## 7. Test on field points outside Samos

- Points surveyed in the water by iSea (CC BY 4.0): Xiromero (Zenodo 13868872), Kythros (14998786),
  Argolic Gulf (18842147).
- Unit: the 10 m cell that holds a point. Points of one cell count once. A cell whose points disagree is
  excluded and counted.
- Target: *Posidonia oceanica* recorded (positive) or another bottom recorded (negative). The translation
  of the attributes is written to `external_mapping.json` after the tables and their PDF descriptions are
  read and before any image of these areas is predicted.
- Excluded and counted: points that mark a limit of a meadow (deep or shallow limit), since they lie on the
  border of both classes; points without a usable bottom description; points outside the satellite water
  mask; points without imagery.
- Imagery: same functions and settings, months September to December, overpasses from the survey year and the
  two years after and before it, 8 calmest clear overpasses.
- **Main result**: cells where the model says that the seabed is visible. The share of points that this
  leaves out is always given beside it.
- Also reported: all points in water; ROC area; result per area and, where recorded, per bottom type and depth.
- Metrics: balanced accuracy, precision, recall, F1, per area and pooled. Intervals: 95 %, bootstrap over
  groups of points linked by steps of at most 300 m.
- The test is run once with the frozen model. Anything tried afterwards is labelled exploratory.

## 8. Changes after this text was written

1. 26 December 2026, before any model was fitted. **Position of the drone maps.** Each drone map is moved by
   its offset from the 2011 orthophoto before the pixels are counted per cell (West 1 +3.0 m east, -3.5 m
   north; West 2 +1.0, -7.0; West 3 +1.0, -2.0; East 1 -1.0, -1.0; East 2 -2.0, 0.0; East 3 -0.5, -1.0). The
   offsets come from the published deposit of the maps (`analysis/A5.3`). They were measured without
   Sentinel-2. Reason: an offset of 7 m is most of a 10 m cell. The result without the move is given as well.

   *Changes 2 to 5 were made after the first results on Samos had been seen. The numbers of run 1 stay in
   `results.json`. The field points had not been used at that time; of their files only the positions and
   the names of the attribute columns had been read, to fetch the images.*

2. After run 1 (leave one site out: balanced accuracy 0.606). **Land adjacency.** Water 80 to 400 m from land
   was darker than open water in every band, by 0.005 in the near infrared, and by a different amount at the
   two sites. The near infrared of the water follows the mean of the surrounding 1 km (R2 up to 0.59 in single
   overpasses), which points to the adjacency correction of the L2A product. A correction without labels was
   added (`composite.adjacency`). Run 2: 0.617.
3. After run 2. **Position of the images.** The visible zone is only 3 to 6 cells wide. A common move of
   5 m to the east and 2.5 m to the south between the orthophoto and Sentinel-2 was estimated from the
   shoreline and the near infrared, without classes of the seabed (`s0_position.py`), and added to the offsets of change 1.
4. After run 2. **Ratio features.** The same model ranked cells well on the other coast but was too bright on
   one coast and too dark on the other. Feature sets `ratio` (each cell between a dark and a bright reference
   of its own surroundings) and `all` were added, with the candidates `lin_ratio`, `gbm_ratio`,
   `gbm_ratio_aug`, `blend_ratio`, `blend_ratio_aug`, `gbm_all` and `blend_all`. `gbm_context`,
   `gbm_context_aug` and `blend_context_aug` were dropped, and 6 random composites are used instead of 12, to
   save time. Run 3 is the final run.
5. **Choice of the frozen model.** The original rule (leave one flight out) cannot see a change of coast,
   because the other flights of the same coast are in training. The frozen recipe is therefore the
   candidate with the lowest root mean square error in the leave-one-site-out test. Its score in
   that test is a development result, since the test was used to choose it. The nested result with the original
   rule is reported beside it. The independent test is that of section 7.
6. **Images of the field points.** The attribute tables have no survey date. The images are from September to
   December of 2023, 2024 and 2025 for all three areas, around the years of publication of the records
   (October 2024, March 2025, March 2026). The near infrared is read for the 10 clearest overpasses and 8 are used.
7. After the model was frozen and before any attribute of the field points or any prediction outside Samos was
   looked at. **Order of the images.** With the first rule the 10 candidates were simply the earliest clear ones
   (September 2023). Now the 20 overpasses with at most 5 % cloud in the tile and a sun elevation nearest to
   that of the training images (37 degrees) are looked at first, and the 10 clearest of them are screened for glint.
8. After the attribute tables were read and before any prediction outside Samos. **Field points.** The translation is in
   `external_mapping.json`. *Cymodocea nodosa* and dead matte count as "absent" in the main result, because the
   target is *Posidonia oceanica*; they are also listed apart, since both are dark cover that the drone
   labels would partly call canopy. Bottom types are assigned in the order of that file. Intervals come from groups
   of points within 300 m as planned; where an area has fewer than 8 such groups, the interval is
   from 150 m blocks and is marked.
9. Correction of a fact in section 5: the nearest labelled cells of the two sites are 4.5 km apart, not 3 km.
10. 26 December 2026, 21:32. The test of section 7 was run once with the frozen model (SHA-256 `90bbe8c8...`). Everything
    in `s10_exploratory.py` was done after it and is exploratory. The shipped model was not changed.
