---
title: Turbofan RUL
emoji: 🛩️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
license: mit
short_description: Remaining useful life, prediction interval, maintenance call
---

# Turbofan remaining useful life

Live demo of a model that predicts how many cycles a jet engine has left, on NASA's C-MAPSS
benchmark. It returns a conformal prediction interval and a maintenance recommendation (ok / plan / replace).

* **The page** replays an official test engine cycle by cycle, against its true remaining life.
* **The API** is documented at `/docs`: `POST /predict`, `POST /monitor/drift`, `GET /health`. Each takes
  `?subset=FD001` to `FD004`.

The study behind the model is in the [project repository](https://github.com/arielmelong/turbofan-rul):
model comparison, interval calibration, maintenance costs, drift monitoring, and N-CMAPSS.

This Space is built by `scripts/deploy_space.py` from the repository. Data: C-MAPSS (Saxena et al.,
2008), downloaded from a public mirror at build time and checked by SHA-256.
