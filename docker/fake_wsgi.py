"""Test-only WSGI entry point: the real app with ``FakeModel`` instead of the production model.

Copied only into the Dockerfile's ``fake`` target (``docker build --target fake``), which
exists to check the container (start-up, /health, the access gate, memory) before a trained
model is available. The default image never contains this file.
"""

from goodware.tools.fakes import FakeModel
from goodware.web import create_app

app = create_app(model=FakeModel())
