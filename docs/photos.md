# From photographs to the engine

The recognition engine reads a mosaic. The modules in `posimap.photos` make one from drone photographs taken over water, where the usual assumptions of mapping software fail: the surface moves and shines, light bends on its way to the seabed, and open water has nothing to match.

![Sun and ripples cleared, camera angle corrected, photographs joined](img/photos.png)

| Module | Task |
|---|---|
| `metadata` | position, height, camera angles, lens and time from the tags of a photograph |
| `camera` | lens distortion, camera tilt, refraction at the water surface |
| `sun` | position of the sun; where its glitter must fall in a photograph |
| `glare` | removes sparkles, ripples and the veil of reflected sky |
| `shots` | several photographs of one place become one clean photograph |
| `rectify` | a tilted photograph as if taken from straight above |
| `match` | shared points, and shared patches of seabed where there are no points |
| `adjust` | places all photographs together on a plane |
| `bundle` | places all photographs together in 3-D: cameras, lens, seabed |
| `colour`, `blend`, `render` | one exposure, seams, the mosaic |
| `mosaic` | the whole chain for flights that look straight down |

There are two ways through. **Flat**: every photograph is a similarity on a plane ([mosaic.md](mosaic.md)). Fast, and right for photographs taken straight down. **3-D**: camera poses, one lens and the seabed are solved together (`bundle`, `render`). Needed when the camera was tilted or the shore is steep.

## 1. Camera, tilt and refraction

A ray that leaves the camera at the angle $\theta_a$ from the vertical continues in water at $\sin\theta_w = \sin\theta_a/n$, $n = 1.34$. From the height $H$ it meets seabed of depth $d$ at the horizontal distance

$$ \rho = H\tan\theta_a + d\tan\theta_w . $$

`Camera.ground` follows a pixel down; `Camera.project` solves the equation for $\theta_a$ by Newton steps and follows a point up. The lens has two radial terms. Both directions agree to a thousandth of a pixel, and with the programs that made the published mosaics to $10^{-11}$ pixels.

`rectify.straighten` traces every cell of a north-up grid back to its pixel. It also returns the angle of view and the *stretch*, the ground size of a photo pixel relative to one straight below. Cells beyond 60° or 2.5 times stretched are left out, and the weight $\cos^2\theta_a/\text{stretch}$ decides which photograph shows a place.

## 2. Sun

`sun.position` gives azimuth and elevation (NOAA equations). A facet of the surface mirrors the sun into the camera when its normal halves the angle between the two directions. The tilt $\beta$ that it needs follows from geometry alone, and Cox and Munk (1954) measured how often facets have it at the wind speed $W$:

$$ p(\beta) = \frac{1}{\pi\sigma^2}\,e^{-\tan^2\beta/\sigma^2}, \qquad \sigma^2 = 0.003 + 0.00512\,W . $$

`sun.glitter` turns this into a picture of the expected glitter, before any pixel is read. It serves to plan flights and as a weight.

## 3. Clearing the surface

What the surface reflects is added to the light from below and has one colour, that of sun and sky. In linear light

$$ I_b = S_b + \beta_b\,s, \qquad b\in\{R,G,B\}. $$

Red light is absorbed within a few metres of water, so over deeper water the red band holds the surface alone. The slopes $\beta_G,\beta_B$ are measured by regression on the ripple pattern of the deep water in the same photograph, and $\beta_b s$ is subtracted. Hedley et al. (2005) do this with near infrared; an ordinary camera has only red.

In shallow water red shows the seabed too, and subtracting it would paint dark beds blue. Ripples are therefore removed only where red is as dark as over deep water, or where the colour is that of deep water plus surface light; the broader veil only over open deep water. Sparkles are saturated mirror images of the sun. They are found as small near-white spots on water that is dark in red and filled from around them.

**Measured on real photographs.** Two photographs of one place share the seabed, not the surface. After alignment their difference is surface pattern and their covariance is seabed.

<!-- glare:begin -->
| 6 places, 0.03 to 1 m | Left after cleaning, median (range) |
|---|---:|
| Surface pattern | 72 % (61 to 91) |
| Seabed detail | 95 % (89 to 99) |

2 more places show open water only and cannot be aligned. At the 2 places with three or more aligned photographs, a stack resembles a photograph that was left out more than a single photograph does (correlation 0.23 against 0.07, 0.44 against 0.41).
<!-- glare:end -->

**Stacking.** Two to five photographs of one place are aligned on the seabed (features for the first guess, then phase correlation of 128-pixel windows in the band of 0.3 to 1.5 m) and combined by the mean of two or the median of more.

## 4. Bundle adjustment

Unknown are the centre and three angles of every camera, one lens for all (focal length, $k_1$, $k_2$), and every tie point in space. Minimised is

$$ \sum_{i} \rho_H\!\Big(\frac{\pi(C_{c_i}, R_{c_i}, L, X_{p_i}) - u_i}{\sigma}\Big) + \sum_c \Big\| \frac{(C_c, R_c) - (C_c, R_c)^{\text{tags}}}{\sigma_{\text{tags}}} \Big\|^2 + \sum_p \Big(\frac{Z_p - Z_p^0}{\sigma_Z}\Big)^2 , $$

with the projection $\pi$ through the water surface, the Huber function $\rho_H$, and weak priors from GPS, barometer and gimbal. A seabed point seen from nearly one direction has no depth of its own; the last term keeps it in place.

The steps are Gauss-Newton with damping. The points are eliminated block by block (Schur complement), so a dense system of the size of the cameras remains. Between rounds, observations beyond four robust standard deviations are dropped.

**The compass.** A drone's heading can be wrong by the same angle in a whole flight. A common error turns every photograph about its own centre, and neighbours then disagree in proportion to the distance between them. `heading_offset` finds the angle that removes the disagreement, before the adjustment starts.

### West 3, rebuilt from its photographs

The program that solved the cameras of the published West 3 mosaic is lost; its result is not. This is the test of the new one. A fifth of the tie points was hidden from the solver:

<!-- rebuild:begin -->
| Cameras from | Median error (px) | 90 % below (px) | Within 2 px (%) |
|---|---:|---:|---:|
| GPS and gimbal tags | 19.85 | 98.8 | 20 |
| tags, compass corrected | 3.45 | 14.4 | 37 |
| original solution, adjusted to its own matches | 0.29 | 1.3 | 95 |
| **this package** | 0.20 | 1.2 | 95 |

77 photographs, 17,068 observations of 6,904 points, solved in 3 seconds. The compass error of the flight, 13 degrees, was found without help.

The engine then read the published and the rebuilt mosaic:

| Mosaic | Agreement with the labels (%) | Same class as from the published mosaic (%) | Canopy, share of the visible seabed (%) |
|---|---:|---:|---:|
| Published | 73.1 | – | 46 |
| Rebuilt | 72.9 | 89 | 46 |
| Rebuilt, glare cleaned | 70.0 | 87 | 46 |

The two mosaics lie 1 m apart to the east and 1 m to the north; the comparison allows for it. Cleaning makes the seabed easier to see for a person. It does not help the engine, which was trained on photographs as they are, so it is an option and not the default.
<!-- rebuild:end -->

## 5. Limits

- No ground control points were used on Samos. A mosaic can be shifted by one to a few metres as a whole.
- The brightest reflections over deep water are weakened, not removed; in a mosaic they can stay as pale spots. On East 2 the whole chain was run with and without cleaning: the engine agrees with the labels at 88.4 % and 88.6 % (91.9 % on the published mosaic, on which the labels were placed).
- `glare` needs some deep water in the photograph to measure the colour of the surface light. Without it only sparkles are removed.
- Tie points need structure. Photographs of open deep water are placed by GPS and the corrected heading.
