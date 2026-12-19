"""WSGI entry point: ``gunicorn wsgi:app`` (see gunicorn.conf.py).

Production mode needs APP_ACCESS_TOKEN and SECRET_KEY, and loads the model with
goodware.ml.artifact.load_production(); startup fails loudly if any of them is missing.
"""

from goodware.web import create_app

app = create_app()
