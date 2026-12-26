# Data

## Training scenes

| Name | Site on Samos | Discs | Water in the mosaic (ha) |
|---|---|---:|---:|
| West 1 | western | 200 | 17.7 |
| West 2 | western | 221 | 23.5 |
| West 3 | western | 206 | 14.3 |
| East 1 | eastern | 198 | 18.7 |
| East 2 | eastern | 207 | 19.4 |
| East 3 | eastern | 198 | 36.0 |
| All | | 1,230 | 129.6 |

- **Camera.** RGB camera of a DJI drone; mosaics of 5 to 10 cm, averaged to 0.25 m. No near infrared, no ground control.
- **Season and light.** All flights were made in November 2026. The training data hold one coast, one camera and one season. Colour changes in training widen this range; they do not replace other coasts.
- **Labels.** 1,230 discs with a radius of 0.5 to 7.5 m, together 1.6 % of the water. A vision-language model (Claude, Anthropic) placed them by reading the mosaics under a written instruction. They are readings of images, not field observations.
- **Teacher maps.** The published drone map of each flight, made by a tree model from the discs of that flight.

The class maps, probabilities, discs and the instruction are in the data deposit of the study (DOI to follow). The mosaics are not public, so the training of the predictors and of the network cannot be repeated from public files alone; the shipped weights, the evaluation code and every score file are here.

## Field data of others

| Data | Use here | Source | Licence |
|---|---|---|---|
| Orthophoto of Asprogiali, western Greece | drone model, test only | iSea, [Zenodo 13866970](https://doi.org/10.5281/zenodo.13866970) | see below |
| Habitat points, Municipality of Xiromero | tests only | iSea, [Zenodo 13868872](https://doi.org/10.5281/zenodo.13868872) | see below |
| Habitat points, Kythros island | satellite model, test only | iSea, [Zenodo 14998786](https://doi.org/10.5281/zenodo.14998786) | see below |
| Habitat points, Argolic Gulf | satellite model, test only | iSea, [Zenodo 18842147](https://doi.org/10.5281/zenodo.18842147) | see below |
| Sentinel-2 L2A | satellite model | Copernicus Sentinel data, European Union, through Earth Search | free and open |

These points were observed in the water by their authors. They were not used for training, for choosing settings or for calibration.

**Licence of the iSea data.** The Zenodo records state CC BY 4.0, while the description files inside the point records state CC BY-NC-ND 4.0. This repository therefore holds no copy, crop or map of them, only counts and scores. The scripts fetch the data from Zenodo.

## Your own labels

A CSV with the columns `easting, northing, radius_m, class` in the coordinate system of the 0.25 m grid (UTM, or the projected system of the mosaic). Classes: 1 canopy, 2 sand, 3 rock with algae, 4 hidden water, 5 thin cover. The web page writes this file.
