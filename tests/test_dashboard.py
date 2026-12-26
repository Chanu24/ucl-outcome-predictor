"""The dashboard must render every tab without an exception."""

import pytest

from ucl_predictor import util

if not util.project_path("models", "deployment.joblib").exists():
    pytest.skip("models not trained", allow_module_level=True)

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def test_dashboard_renders():
    app = AppTest.from_file(str(util.project_path("dashboard", "app.py")), default_timeout=120).run()
    assert not app.exception
    assert app.metric[0].value.endswith("%")
