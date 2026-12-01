---
title: Turbofan RUL
emoji: 🛩️
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Remaining useful life, prediction interval, maintenance call
---

# Turbofan remaining useful life

Demo of a model that predicts how many cycles a jet engine has left, on NASA's C-MAPSS
benchmark. It gives a conformal prediction interval and a maintenance recommendation (ok / plan / replace).

Pick a subset and an official test engine, then replay its history cycle by cycle, against its true
remaining life. The answers were computed in advance by the served model, with the same code as
the API's `POST /predict`. The API itself runs from the
[project repository](https://github.com/arielmelong/turbofan-rul) with `make docker`.

The repository also holds the study behind the model: model comparison, interval calibration,
maintenance costs, drift monitoring, and N-CMAPSS.

Built by `scripts/deploy_space.py --static`. Data: C-MAPSS (Saxena et al., 2008).
