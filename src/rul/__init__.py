"""Remaining-useful-life prediction for turbofan engines (NASA C-MAPSS).

Module map, in pipeline order:

* data, conditions, pipeline - loading, operating regimes, windows and features
* models, metrics, cv, stats - models, error metrics, grouped CV, rank tests
* benchmark (RQ1), uncertainty (RQ2), policy (RQ3), augment (RQ4),
  shifts (RQ5), ncmapss (RQ6) - one module per research question
* drift, serve, api, demo - drift monitor, building and serving the model
* train, analysis - the v1.0 reference run and the data-analysis helpers
"""

__version__ = "1.0.0"
