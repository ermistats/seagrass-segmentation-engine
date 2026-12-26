"""Network for one split: trains on some flights, stores probabilities of the held-out ones at the labelled pixels.

usage: train_samos_net.py NAME HELD_OUT[,HELD_OUT...] [key=value ...]      (HELD_OUT "none" trains on all six)
writes runs/net/NAME/{HELD}.npz, net.pt and log.txt
"""

import json
import sys
import time

import numpy as np

from posimap.labels import Discs
from posimap.net import predict, save
from posimap.train_net import Config, TrainingScene, train
from samos import FLIGHTS, RUNS, flight, table


def main():
    name, held = sys.argv[1], [f for f in sys.argv[2].split(",") if f != "none"]
    cfg = Config(**{k: type(getattr(Config, k))(v) for k, v in (a.split("=") for a in sys.argv[3:])})
    out = RUNS / "net" / name
    out.mkdir(parents=True, exist_ok=True)
    scenes = []
    for f in FLIGHTS:
        if f not in held:
            d = flight(f)
            water = d["water"] & d["valid"]
            scenes.append(TrainingScene(d["rgb"], water, d["land"] & d["valid"], d["cls"], Discs(d["discs"])))
    t0 = time.time()
    with open(out / "log.txt", "w") as log:
        net = train(scenes, cfg, log=lambda s: (log.write(s + "\n"), log.flush()))
        save(net, out / "net.pt", held_out=held, **net.meta)
        for f in held:
            d, t = flight(f), table(f)
            p = predict(net, d["rgb"])
            q = p.reshape(-1, 6)[t["i"]]
            land = p.argmax(2) == 5
            both = d["valid"] & (d["water"] | d["land"])
            iou = (land & d["land"] & both).sum() / ((land | d["land"]) & both).sum()
            np.savez(out / f"{f}.npz", p=q, land_iou=iou)
            w = q[:, :5].argmax(1) + 1
            s = dict(flight=f, agreement=float((w == t["y"]).mean()), land_iou=float(iou), seconds=time.time() - t0)
            log.write(json.dumps(s) + "\n")
            log.flush()
            print(name, json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
