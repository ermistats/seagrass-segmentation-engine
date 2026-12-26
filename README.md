# Seagrass Segmentation Engine

**Calibrated segmentation of seagrass canopy in drone imagery of shallow coasts.** Python package and command: `posimap`.

![How the engine reads 150 m of coast: two experts, their combination, the map and its confidence](docs/img/engine.png)

The engine takes a drone mosaic and returns, for every 25 cm of water, the probability of canopy, sand, rock with algae, and water whose bottom cannot be seen. It needs no labels, no depth, no near infrared and no shoreline file.

In the picture above, the trees take the shadow of a sandbank for canopy. The network, which sees the shape of the whole bank, does not. Each expert covers the weak side of the other.

<!-- external-short:begin -->
> In a bay 530 km from its training sites, **36 of the 37 points it decided agree with what field surveyors saw in the water**, among them all 16 that are *Posidonia oceanica*.
<!-- external-short:end -->

## The engine

It is a chain of modules. Each can be used alone.


| Stage | What it does | In numbers |
|---|---|---|
| **0. Photographs** | sun glare and ripples cleared, camera angle, lens and refraction corrected, all photographs joined | [`posimap.photos`](docs/photos.md) |
| **1. Grid** | any mosaic, any projection, averaged to one metric grid | 0.25 m |
| **2. Expert 1: trees** | measures each pixel: logarithmic colour, contrast with the surroundings, texture | 35 predictors, 1,100 trees |
| **3. Expert 2: network** | reads shape and setting, and finds the shoreline | ResNet-18 U-Net, 13.1 M parameters |
| **4. Combination** | product of both opinions, calibrated on a site that neither was trained on | exponents 0.25 and 0.75, temperature 1.07 |
| **5. Correction** | optional: a few clicks of a user, as a convex problem with the engine as prior | solved in under a second |
| **6. Map** | smoothing, removal of specks and of sun glint offshore, areas with bounds | smallest patch 4 m² |

What makes it work on a coast it has never seen:

- **Logarithms.** In shallow water light multiplies and depth attenuates exponentially. In the logarithm both become sums, and brightness cancels in every ratio and every difference with the surroundings.
- **Water that changes in training.** Each training window gets a new exposure, colour cast, haze and blur. The trees get the same in the space of their predictors, where a change of light is a shift and a change of clarity a factor.
- **Points that become shapes.** Only 1.6 % of the water is labelled, as small discs. The trees of each flight turn its discs into a dense map, and the network learns shapes from that. No scene lends anything to another.
- **Knowing what it cannot see.** Hidden water is a class of its own, so deep water is never counted as bare or as canopy.

### Before the engine: from photographs to a mosaic

![Sun and ripples cleared, camera angle corrected, photographs joined](docs/img/photos.png)

Ordinary mapping software fails over water: the surface moves and shines, light bends on its way to the seabed, and open water has nothing to match. `posimap.photos` handles this:

- **Sun.** Where the glitter must fall follows from the time, the place and the camera. Sparkles are filled, and ripples are subtracted with the red band, which sees the surface but not the deep seabed.
- **Camera angle and lens.** Every pixel is followed through the lens, the tilt and the refraction at the surface, down to the seabed and back.
- **Repeated shots.** Several photographs of one place, taken at any heading, become one.
- **Matching and placing.** Points and patches of seabed tie the photographs together, on a plane or in full 3-D with a bundle adjustment under water. It finds a wrong compass by itself.
- **Joining.** One exposure for all, the best view for every place, seams that do not show.

<!-- photos-short:begin -->
**Tested on real photographs.** Cleaning leaves 72 % of the surface pattern and 95 % of the seabed detail (medians of 6 places). West 3 was rebuilt from its 77 photographs: at tie points hidden from the solver the median error is 0.20 pixels, against 20 with the drone's own tags. The engine reads the rebuilt mosaic as well as the published one (72.9 % and 73.1 % agreement with the labels). East 1 and East 2, joined on a plane from their photographs alone, give the same class as the published mosaics on 93 and 94 % of the water.
<!-- photos-short:end -->

Equations and tests: [docs/photos.md](docs/photos.md).

### What each part adds

Trained on one side of the island, tested on the other:

<!-- parts:begin -->
| Engine | Agreement, five classes (%) | F1 of canopy (%) |
|---|---:|---:|
| Trees as published, one model for all | 74.7 | 74.8 |
| + centred colours and simulated water | 77.0 | 78.6 |
| Network alone | 81.9 | 87.2 |
| **Both experts, calibrated** | 83.5 | 87.4 |
| **Finished map**: shoreline, smoothing, no offshore glint | 84.1 | 87.9 |
<!-- parts:end -->

![Agreement and F1 on three levels of difficulty](docs/img/levels.png)

For comparison, a tree model that is trained for each flight on about 200 labels of its own reaches 82.0 % and 80.5 %. The full derivation, the loss and all settings are in [docs/engine.md](docs/engine.md).

### Look inside

```python
from posimap import Discs, Engine

e = Engine.open("mosaic.tif")

e.prob  # (rows, columns, 5) calibrated probabilities
e.opinion("trees")  # the map of one expert alone; also "network"
e.disagreement()  # where the experts see different things, 0 to 1
e.seconds  # time spent in each stage

e.suggest(8)  # uncertain places worth a look
e.correct(Discs([[812, 440, 8, 1]]))  # column, row, radius in pixels, class
e.result()["areas"]["10-150 m from shore"]
e.write("out")  # GeoTIFF, GeoJSON, report
```

`posimap engine` prints the parts, settings and checksums of the installed engine.

## All six areas

Every area below was mapped by an engine that was trained **only on the other side of the island**, about 5 km away. Left or top the mosaic, right or bottom the map.

### Western site

![West 1, West 2 and West 3, mosaic and map](docs/img/areas_west.png)

### Eastern site

![East 1, East 2 and East 3, mosaic and map](docs/img/areas_east.png)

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

Scores compare the finished maps with labels read from the imagery. More on each area in the [model card](docs/model_card.md).

## Checked in the water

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

## Install and use

```bash
git clone https://github.com/ermistats/seagrass-segmentation-engine.git
cd seagrass-segmentation-engine

pip install -e ".[net]"      # both experts
pip install -e .             # trees only, without PyTorch; needs a land polygon

posimap mosaic photographs/ -o a.tif      # drone photographs to a mosaic
posimap map a.tif b.tif c.tif -o out     # classes, probabilities, canopy outlines, report
posimap app a.tif b.tif c.tif            # the same in the browser, with corrections
posimap map a.tif --labels a_labels.csv  # apply saved corrections
posimap train --scene a.tif a.csv --scene b.tif b.csv -o trees.txt
```

Python 3.10 or newer, tested on Linux and macOS. The network uses CUDA or Apple Metal if there is one. The weights are part of the package (30 MB). Each Samos flight, 14 to 36 ha of water, takes half a minute to a minute on an Apple M4 Pro, and a few seconds when it is opened again.

![The web page: six areas, the map, the opinion of each expert, corrections](docs/img/app.png)

The page runs on your computer and sends nothing out. It shows the map, its confidence, each expert alone and where they disagree. A click with a class corrects the map at once.

| Output | Content |
|---|---|
| `*_classes.tif` | class codes 1 to 6 with a colour table, 0.25 m |
| `*_probability.tif` | five bands, probability of each water class × 255 |
| `*_canopy.geojson` | canopy outlines in WGS 84 with their area |
| `*_report.json` | areas by class and by distance from the shore, with canopy bounds |

## Satellite

<!-- satellite:begin -->
Sentinel-2, 10 m cells, *canopy above half*. **Experimental**: useful along the coast it was trained on, not yet a general mapper.

| Test | Reference | Cells | Balanced accuracy (%) |
|---|---|---:|---|
| Samos, 150 m blocks | drone map | 4,965 | 80 (78 to 83) |
| Samos, new flight | drone map | 4,965 | 78 (75 to 80) |
| Samos, new site (used to choose the recipe) | drone map | 4,965 | 70 (66 to 74) |
| Xiromero, western Greece | points in the water | 117 | 72 (62 to 80) |
| Argolic Gulf | points in the water | 159 | 58 (40 to 69) |
| Kythros island | points in the water | 36 | 50 (33 to 66) |

Whether the seabed can be seen at all is recognised well, also at a new site (92 %). Details in [docs/satellite.md](docs/satellite.md).
<!-- satellite:end -->

## Scope

- Trained on six flights of November 2026 at two sites on Samos, Greece, with one RGB camera, and tested on one other coast. Elsewhere, look at the confidence layer and check a few places first.
- It maps *canopy as seen from above* and does not name the species. Dense algae and dead matte can look like canopy.
- Hidden water is reported as unknown and enters the upper bound of the canopy area.
- Thin cover is rarely recognised. See the [confusion matrix](docs/model_card.md#where-it-fails).

## Documentation

| | |
|---|---|
| [Photographs](docs/photos.md) | sun glare, camera angle, refraction, matching, bundle adjustment, joining |
| [The engine](docs/engine.md) | physics, predictors, network, loss, calibration, correction |
| [Model card](docs/model_card.md) | intended use, scores by area, choices, known failures |
| [Satellite](docs/satellite.md) | Sentinel-2 composites, canopy share of a 10 m cell |
| [Data](docs/data.md) | training scenes, labels, field data of others |
| [Reproduce](docs/reproduce.md) | every command, from raw files to figures |

```
src/posimap/engine.py    the engine: runs the stages, holds the experts, corrects, writes
src/posimap/             raster, features, gbt, net, train_net, adapt, post, shore, metrics, cli
src/posimap/photos/      sun, glare, camera, rectify, shots, match, adjust, bundle, colour, blend, render, mosaic
src/posimap/app/         local web page (standard library server, plain JavaScript)
src/posimap/satellite/   STAC search, composite, features, model, mapping
scripts/                 preparation, training, benchmarks, figures
benchmarks/              rules and result files
tests/                   offline; one network test is marked
```

## Citation and licence

Cite with [CITATION.cff](CITATION.cff). Code and weights: [MIT](LICENSE). The encoder starts from the ImageNet weights of torchvision (BSD 3-Clause). Data of others: see [docs/data.md](docs/data.md).
