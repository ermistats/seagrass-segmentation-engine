# Reproducing the numbers

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,net,plots]"
pytest                    # offline, a few seconds
pytest -m network         # one Sentinel-2 request
```

## From public files

```bash
python scripts/fetch_asprogiali.py      # streams the orthophoto, keeps the 0.25 m version (about 30 MB)
python scripts/external_asprogiali.py   # -> benchmarks/drone/external_asprogiali.json
```

The satellite benchmark also needs the class maps of the study's data deposit; see [satellite.md](satellite.md).

## From the original mosaics

```bash
export POSIMAP_MOSAICS=... POSIMAP_DEPOSIT=...
python scripts/prepare_samos.py                                     # data/samos/*.npz

python scripts/benchmark_trees.py block                             # own labels, 50 m blocks
python scripts/benchmark_trees.py flight centred
python scripts/benchmark_trees.py site centred
python scripts/benchmark_trees.py site plain                        # without centring and augmentation

python scripts/train_samos_net.py r18_all none steps=1200           # the shipped network
for s in "" _s1; do                                                 # new site, two seeds
  python scripts/train_samos_net.py r18_not_west$s west1,west2,west3 steps=1000 seed=$([ -z "$s" ] && echo 0 || echo 1)
  python scripts/train_samos_net.py r18_not_east$s east1,east2,east3 steps=1000 seed=$([ -z "$s" ] && echo 0 || echo 1)
done
for f in west1 west2 west3 east1 east2 east3; do                    # new flight
  python scripts/train_samos_net.py r18_not_$f $f steps=1000
done

python scripts/benchmark_drone.py                                   # -> benchmarks/drone/results.json
python scripts/eval_adapt.py site                                   # -> benchmarks/drone/adapt.json
python scripts/build_weights.py                                     # -> src/posimap/weights/
python scripts/benchmark_maps.py                                    # -> benchmarks/drone/maps.json
python scripts/figures_drone.py && python scripts/figures_engine.py # -> docs/img/
python scripts/update_docs.py                                       # tables of README.md and docs/
python scripts/open_samos.py --unseen                               # all six areas in the web page
```

## The photograph modules

They need original photographs, which are not public.

```bash
python benchmarks/photos/glare.py FOLDER_OF_PLACES                  # repeated shots -> glare.json
python benchmarks/photos/rebuild.py PHOTOS TAGS PLAN MOSAIC WORK    # West 3 in 3-D -> rebuild.json
python benchmarks/photos/mosaic.py --help                           # East 1 and East 2 -> mosaic.json
```

One training run takes about six minutes on an Apple M4 Pro. Results on another device differ in the last digits, because GPU arithmetic is not bitwise reproducible.
