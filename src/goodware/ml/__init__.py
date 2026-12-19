"""Model development: feature pipelines, model registry, metrics and the production artifact.

Importing this package (or ``goodware.ml.artifact``) is cheap: torch, xgboost, lightgbm and
catboost are imported only when a model that needs them is built, fitted or unpickled.
"""
