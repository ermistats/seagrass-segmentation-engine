# Drone benchmark: rules

## A. Samos, six flights at two sites

- **Data.** Six mosaics at 0.25 m, 1,230 labelled discs (1,227 with water pixels), at most 500 pixels per disc, 243,618 pixels in all. Labels were read from the imagery; they are not field observations. The scores therefore measure agreement with labels.
- **Levels.** *Same flight*: five folds of 50 m blocks, whole discs, a model per flight. *New flight*: trained on five flights, tested on the sixth. *New site*: trained on the three flights of one site, tested on the three of the other, about 5 km away.
- **Isolation.** The dense teacher map of a training flight was made from the discs of that flight alone. Nothing of a held-out flight enters training, normalisation constants or calibration.
- **Settings.** The weight of the network in the combination and the temperature are chosen at one site and applied to the other.
- **Scores.** Agreement over five classes, mean recall, and precision, recall and F1 of canopy, over the pooled pixels. Intervals: 95 % bootstrap over discs. Runs with another random seed are reported beside the first.

## B. Asprogiali, western Greece: field points

Written before any prediction was made at this site. The model is frozen first (all six Samos flights) and run once.

- **Image.** Drone orthophoto of iSea (Zenodo 13866970, CC BY 4.0), averaged to 0.25 m. No labels, no correction, no land polygon.
- **Points.** Habitat points observed in the water by iSea (Zenodo 13868872, CC BY 4.0) inside the orthophoto. Points flagged as deep limit are left out: they mark an edge, not a cover.
- **Unit.** The map in a circle of 3 m around the point, the stated positional accuracy. A point is called *canopy* if canopy is the largest class among visible pixels in the circle, *other* if sand, rock or thin cover is. If more than half of the circle is hidden water, land or without photograph, the point is *not decided* and is counted separately.
- **Truth.** *Posidonia oceanica* is canopy. Sand, rock and dead matte are other. Dead matte is also reported alone, because it looks like canopy from above.
- **Scores.** Balanced accuracy, precision, recall, F1, with exact counts and 95 % bootstrap intervals over points. Also the area under the ROC curve of the mean canopy probability in the circle, which does not depend on a threshold.
- **Reading.** One bay, a few dozen points, chosen by iSea for its own survey. Later variants are exploratory and are named so.
