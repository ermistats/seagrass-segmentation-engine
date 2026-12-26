# Model card: posimap engine 0.1

| | |
|---|---|
| Input | RGB mosaic, any resolution up to 0.25 m, georeferenced |
| Output | probabilities of canopy, sand, rock with algae, hidden water, thin cover; land mask |
| Parts | LightGBM, 1,100 trees on 35 predictors (4 MB); ResNet-18 U-Net, 13.1 M parameters (26 MB) |
| Trained on | six flights, two sites on Samos, 1,230 labelled discs, 130 ha of water |
| Labels | placed by a vision-language model (Claude, Anthropic) that read the mosaics under a written instruction; not field observations |
| Licence | MIT |

## Intended use

Mapping visible canopy, sand and rock along shallow, clear coasts from drone mosaics; finding places worth a visit; comparing the drawn extent of seagrass with imagery. A person should look at the map, at the confidence layer and at some of the suggested places before using an area.

Not intended: naming a species, legal delimitation of a habitat without a field survey, turbid water, imagery coarser than 0.25 m.

## Scores by area, engine trained on the other site

<!-- flights:begin -->
| Area | Agreement (%) | Canopy precision (%) | Canopy recall (%) | F1 of canopy (%) | Shoreline, IoU (%) | Canopy, 10 to 150 m from shore | Share of the visible seabed |
|---|---:|---:|---:|---:|---:|---:|---:|
| **West 1** | 88.3 | 88.6 | 91.0 | 89.8 | 96 | 5.5 ha | 62 % |
| **West 2** | 80.3 | 71.4 | 97.3 | 82.3 | 93 | 4.5 ha | 54 % |
| **West 3** | 73.1 | 78.9 | 92.8 | 85.3 | 87 | 4.7 ha | 46 % |
| **East 1** | 85.8 | 80.9 | 94.7 | 87.3 | 89 | 4.0 ha | 50 % |
| **East 2** | 91.9 | 91.6 | 97.6 | 94.5 | 94 | 4.2 ha | 54 % |
| **East 3** | 85.9 | 96.4 | 79.1 | 86.9 | 93 | 3.7 ha | 34 % |
| All six | 84.1 | 85.2 | 90.7 | 87.9 | | | |
<!-- flights:end -->

## Points observed in the water, western Greece

<!-- external:begin -->
One run of the frozen model in Asprogiali, a bay of western Greece 530 km from Samos, with rules fixed beforehand. Habitat points were observed in the water by iSea.

**36 of 37 decided points are right.** Another 15 lie in water that the map calls hidden.

| Observed in the water | Points | Mapped as canopy | Mapped as other | Hidden, not decided |
|---|---:|---:|---:|---:|
| *Posidonia oceanica* | 28 | 16 | 0 | 12 |
| Rock | 12 | 1 | 11 | 0 |
| Sand | 9 | 0 | 6 | 3 |
| Dead matte | 3 | 0 | 3 | 0 |

Balanced accuracy 98 % (92 to 100), precision 94 % (80 to 100). Area under the ROC curve of the canopy probability over all 52 points, hidden ones included: 0.93. One bay.
<!-- external:end -->

## Choices made on the benchmark

- **Trees.** Centring and augmentation were kept after five variants had been compared at the level *new site*. Without them the trees reach 74.7 % there instead of 77.0 %.
- **Network.** One architecture and one set of training settings; the first that was tried. Two random seeds.
- **Combination.** Weight and temperature are chosen at one site and applied to the other.
- **Correction.** The two prior strengths were chosen among eight pairs at the level *new site*.
- **Glint rule.** The withdrawal of offshore patches was added after a look at the map of West 2, and its two limits were set on Samos. It raises the finished maps from 83.6 % to 84.1 %.
- **Western Greece.** Nothing was chosen there. The rules were written and the model was frozen before the image was read. The glint rule came later; it changes none of the 52 calls.

The scores on Samos can therefore be slightly favourable; the field points are not affected.

## Where it fails

<!-- confusion:begin -->
New site, per cent of the labelled pixels of a class (rows: label, columns: map):

| | Canopy | Sand | Rock with algae | Hidden water | Thin cover | Pixels |
|---|---:|---:|---:|---:|---:|---:|
| **Canopy** | 90 | 4 | 1 | 4 | 1 | 74,325 |
| **Sand** | 5 | 85 | 8 | 1 | 1 | 65,368 |
| **Rock with algae** | 7 | 21 | 71 | 0 | 0 | 14,730 |
| **Hidden water** | 5 | 5 | 1 | 88 | 2 | 80,180 |
| **Thin cover** | 42 | 37 | 0 | 18 | 3 | 9,015 |
<!-- confusion:end -->

- **Thin cover** is rarely recognised: it is called canopy or sand. Two thirds of its labels lie in one flight. **Rock** near the shore is taken for sand in one case of five.
- **Bright reflections** near the coast can pass for sand. West 2 was flown over a sunlit, rippled sea and has the lowest precision.
- **The edge of visibility.** Dark canopy fades into dark water over several metres; the border between *canopy* and *hidden* is the least certain line of a map, and the confidence layer shows it.
- **Dead matte** has the colour and texture of a bed from above.

## Confidence

Temperature-scaled on the other site. <!-- calibration:begin -->On scenes of a new site the mean gap between confidence and agreement is 2.8 points.<!-- calibration:end -->

![Agreement among the most confident pixels](img/confidence.png)

## Labels added by a user

<!-- adapt:begin -->
Each flight's discs were split into a pool to label from and a half to score on, eight times. New site, agreement (%):

| Labelled discs | 0 | 10 | 20 | 40 | 80 |
|---|---:|---:|---:|---:|---:|
| Corrected model, places it suggests | 83.1 | 83.1 | 84.0 | 85.4 | 86.7 |
| Corrected model, random places | 83.1 | 83.4 | 83.7 | 85.0 | 86.3 |
| Tree model trained on these discs alone | – | 54.8 | 66.6 | 71.1 | 78.3 |
<!-- adapt:end -->
