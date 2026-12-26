# The flat mosaic

How `posimap.photos.mosaic` turns a folder of drone photographs into a georeferenced mosaic. It is meant for flights that look straight down over water, where most photographs show no corner that a feature detector could hold on to. For tilted cameras and steep shores there is a second way in 3-D ([photos.md](photos.md)).

```bash
posimap mosaic photos/ -o mosaic.tif
posimap mosaic photos/ -o mosaic.tif --water-level -36 -62     # take-off points 36 and 62 m above the sea
posimap map mosaic.tif -o out                                  # the engine reads the result
```

```python
from posimap.photos.mosaic import make_mosaic

r = make_mosaic("photos/", "mosaic.tif", res=0.08)
r.report["network"]["placed_by"]  # {"points": ..., "seabed": ..., "position": ...}
r.placements[0].corners  # map positions of the corners of a photograph
```

```mermaid
flowchart LR
  T[Tags<br/>position, height,<br/>angles, lens] --> N
  P[Photographs] --> F[Points<br/>SIFT, RANSAC]
  F --> H[Height above the water<br/>heading error of each flight]
  H --> N[Network of<br/>similarities]
  N --> S[Shapes of the seabed<br/>correlation of 12 m pieces]
  S -- three rounds --> N
  N --> C[One light<br/>for all photographs]
  C --> B[Seams, GeoTIFF<br/>and report]
```

## 1. One photograph on the plane

Position, height, angles, lens and time come from the EXIF and XMP tags. Let $H$ be the height above the water, $f$ the focal length in widths of the image, $(x, y, 1)$ the ray of a pixel and $\delta$ the recorded tilt from straight down. The ray meets the water at

$$ U = \frac{H\,x}{\cos\delta + y\sin\delta}, \qquad V = \frac{H\,(\sin\delta - y\cos\delta)}{\cos\delta + y\sin\delta}, $$

in metres to the right and towards the upper edge of the image, counted from the point below the drone. On the map each photograph $k$ is shifted, turned and scaled:

$$ E = a_k U - b_k V + t_{x,k}, \qquad N = b_k U + a_k V + t_{y,k}. $$

The scale $s_k = \sqrt{a_k^2 + b_k^2}$ is free within limits, because seabed at depth $d$ appears smaller by $1 + d/(1.34\,H)$.

**Height above the water.** Drones record the height above the take-off point, which is often a cliff or a road. `water_level` states where the water is relative to it. Without that number it is measured: seen from $H$, shared points shift by $B/H$ between two photographs taken $B$ metres apart, so every matched pair gives $H$, and the median over the pairs of a flight is used. With fewer than five such pairs the take-off point is assumed to lie at the water's edge, and the report says so.

## 2. What two photographs share

**Points.** SIFT on copies 1,536 pixels wide after local contrast equalisation, up to 3,000 per photograph. A match must be closer than 0.75 times the second best. RANSAC keeps matches that agree on one similarity within 3 pixels; at least 20 must remain and span 2 % of the image. This works on land, rocks and walls.

**Shapes of the seabed.** Every pair that may overlap is drawn on the map grid (0.25 m) at its present placement, in the mean of green and blue. A difference of Gaussians with $\sigma$ = 1 and 4 m keeps sand patches and meadow edges and drops waves and vignetting. Pieces of 12 m from one photograph are searched for in the other by normalised cross-correlation. A piece counts only if

- 70 % of it is water without glitter,
- its gradients point in more than one direction (coherence of the structure tensor below 0.6; stripes are wave crests),
- it correlates with at least 0.6, and 0.05 better than anywhere outside its own peak,
- the piece found leads back to where the search began, within 0.7 pixels,
- the pieces of the pair agree on one shift, and turn by less than 2.5° and stretch by less than 5 % together.

## 3. Network adjustment

All unknowns enter linearly. With shared points $p$ seen at $u_{ip} = (U, V)$ in photograph $i$ and $u_{jp}$ in $j$, and $X_k$ the similarity of photograph $k$, the survey minimises

$$ \sum_{(i,j),p} \frac{\lVert X_i u_{ip} - X_j u_{jp} \rVert^2}{\sigma_p^2} + \sum_k \frac{\lVert t_k - g_k \rVert^2}{\sigma_g^2} + \sum_k \frac{(s_k - 1)^2}{\sigma_s^2} + \sum_k \frac{(\omega_k - \varphi_{f(k)})^2}{\sigma_\omega^2} + \sum_f \frac{\varphi_f^2}{\sigma_\varphi^2} + \sum_{(i,j)} \frac{(s_i - s_j)^2}{\sigma_n^2}, $$

where $g_k$ is the recorded position, $\omega_k$ the turn away from the expected heading and $\varphi_f$ the heading correction that all photographs of flight $f$ share. The normal equations are sparse and are solved directly.

| Standard deviation | Value | |
|---|---:|---|
| $\sigma_p$ points | 0.3 m | on land 3 m once the seabed is used: cliffs and trees do not lie on the plane |
| $\sigma_p$ seabed | 1.0 m, then 0.5 m | times $\sqrt{m/6}$ for $m$ > 6 pieces of one pair, which err together |
| $\sigma_g$ position | 2.5 m | |
| $\sigma_s$ scale | 0.10 | 0.05 while the points are being checked |
| $\sigma_\omega$ turn | 0.02 (1.1°) | 0.05 while the points are being checked |
| $\sigma_\varphi$ flight | 0.02 (1.1°) | against the first estimate |
| $\sigma_n$ neighbours | 0.03 | photographs that may overlap see similar depth |

**Order of the solutions.**

1. *Turns and scales free.* Groups of matched photographs that reach over more than 40 m are turned by their positions alone. The circular median of found minus recorded heading is the first estimate of $\varphi_f$. A gimbal that points straight down can report a heading that is wrong by the same angle for a whole flight: 90° and 139° in the test below. If the tags also hold the heading of the drone body, the one that scatters less is used.
2. *Near the corrected heading.* Pairs whose points disagree by more than 2.5 m in the median are dropped, and the network is solved again, up to four times.
3. *Seabed, three rounds.* Search over 6 m, then twice over 3 m, each round from the placement of the one before. Pairs that disagree by more than 2 m (second round) or 1 m (third) are dropped. A photograph that the seabed pulls to a scale outside 0.90 to 1.25, by more than 6° or by more than 10 m loses all its seabed ties. In the end single pieces beyond 1.5 m go.

The report names for each photograph what holds it: *points*, *seabed*, or *position*, when it shares nothing with a neighbour and only its recorded position and the corrected heading place it.

## 4. One light

Exposure, white balance and the reflection of the sky differ from photograph to photograph. Their logarithms add up, so photograph $k$ gets the offset

$$ o_{kc}(u, v) = g_k + h_{kc} + s_k u + t_k v $$

for colour $c$ and image coordinates $u, v \in [-1, 1]$. The unknowns minimise $\sum w\,\lvert (\log I_{ic} - o_{ic}) - (\log I_{jc} - o_{jc}) \rvert^2$ over samples every 3 m in all overlaps, taken from copies with cells of 1 to 2 m, in which waves average out. Priors hold $g$ at 0 ± 0.5, $h$ at ± 0.10 and the slopes at ± 0.15. The weight $w$ falls for dark samples, which are mostly noise, and is divided by the residual beyond 0.05 (six rounds of reweighting). A last term pulls neighbours towards equal exposure with 0.3 of the weight of their common samples; it keeps chains of narrow overlaps from drifting and leaves a part of very large differences in place.

Before that, `remove_sky` takes the reflection of the sky off deep water, by the regression of Hedley et al. (2005) with red in place of near infrared. It acts only where the seabed shows no detail of its own.

## 5. Seams

Of several photographs within 8 m the best is drawn: sharpness (variance of the Laplacian) times the share that is not burnt out. A place then belongs to the photograph whose centre is nearest. With the distances $d_k$ to the centres and $e_k$ to the edge of photograph $k$ the weights are

$$ w_k = \exp\!\Big(\!-\frac{d_k - \min_j d_j}{2\ \text{m}}\Big)\;\mathrm{clip}\Big(\frac{e_k}{3\ \text{m}},\ 0.02,\ 1\Big). $$

Along the line between two centres the distance difference grows by 2 m per metre, so the change from 90 % of one photograph to 90 % of the other takes 4.4 m. Elsewhere the nearest stands alone and stays sharp.

**Glare.** `clean(image, photo) -> (image, weight)` is called for every photograph before its light is measured. The weight $q_k$, 0 in glare and 1 where the view is clear, enters as distance, $d_k \rightarrow d_k + 60\ \text{m}\,(1 - q_k)$, and as a factor of $w_k$: glare is shown only where no other photograph sees the place. `--clear-glare` uses `posimap.photos.glare`.

The mosaic is drawn in tiles of 2,048 pixels and written as a compressed GeoTIFF with an alpha band, north up, with corners on multiples of the pixel. The size of a survey is limited by the disk, not by the memory.

## 6. Test against the published mosaics

East 1 and East 2 come from 244 photographs in two flights, with copies 1,536 pixels wide. Numbers in [`benchmarks/photos/mosaic.json`](../benchmarks/photos/mosaic.json).

**Blending alone.** With the stored placement and colours of the published mosaics, after the same JPEG compression:

| Difference in grey levels (0 to 255) | East 1 | East 2 |
|---|---:|---:|
| Mean | 0.19 | 0.18 |
| 99th percentile | 3 | 3 |
| Mean without the JPEG step (this package writes without loss) | 1.4 | 1.3 |

Most of the rest above 10 grey levels sits at the edges of photographs. The fade there is computed for each pixel; the earlier program read it from a table of 64 x 36 cells that lay half a cell, 0.9 m, off. The colour offsets, solved again, agree to 0.005 in the logarithm.

**The whole chain**, from photographs and metadata. *Given*: height of the take-off points and lens as in the published run. *Automatic*: neither. *Repeat*: the earlier program itself, run again on the same copies, which shows how far two runs of one method are apart when a few matches differ.

| | East 1 | East 2 |
|---|---:|---:|
| **Middle of a photograph against the published placement, median (90 %), m** | | |
| Given | 0.80 (2.1) | 1.39 (4.4) |
| Automatic | 1.26 (2.9) | 1.18 (2.7) |
| Repeat | 0.67 (2.0) | 1.16 (2.3) |
| **Mean difference to the published mosaic (99th percentile), same photographs drawn** | | |
| Given | 8.9 (88) | 9.1 (100) |
| Automatic | 9.9 (99) | 9.0 (99) |
| Repeat | 8.7 (88) | 8.3 (93) |

A shift of a metre between two sharp images of rocks and meadow edges is enough for these differences.

Automatic heights put the water at -58.3 and -39.0 m relative to the take-off points; the published run used -62 and -36 m. Within the survey, shared points agree to 0.18 m and seabed to 0.30 m in the median. Of the 244 photographs 156 are held by points, 48 by the seabed alone and 40 by their position. Placing them takes a little over two minutes with four threads.

**What the engine sees.** The recognition engine on each mosaic and on the published one, same 0.25 m grid:

| Share of the water with the same class (%) | East 1 | East 2 |
|---|---:|---:|
| Published placement, blended here | 99.1 | 99.0 |
| Given | 94.3 | 93.6 |
| Automatic | 93.4 | 94.0 |

The canopy area of the two full chains differs from that of the published mosaics by 1 to 2.4 %.

**Against a 3-D solution.** A bundle adjustment of the same photographs knows tilt, lens, refraction and relief. The flat placements lie 1.5 m (published), 1.9 m (repeat), 1.9 m (given) and 2.0 m (automatic) from it in the median. It started from the published placement and stayed near it, so this is no contest between the four; it is the size of the error that a flat model has here. The camera leaned forward by 0.7° in the median, recorded as exactly straight down.

## 7. Limits

- One similarity per photograph: relief, lens distortion, roll and errors of the recorded tilt are not modelled. At 100 m height, 1° of unrecorded tilt moves a photograph by 1.7 m. Photographs tilted by more than 10° are left out.
- No ground control. The absolute position is that of the drone's receiver, averaged over the survey.
- Photographs placed by *position* carry its full error, a few metres.
- Water is recognised by its blue to turquoise colour. Seabed ties are not found in green or brown water.
