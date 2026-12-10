"""Runs the real Streamlit script headlessly against a temporary database."""
import os
import sys

import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "backend"))


@pytest.fixture()
def temp_database(tmp_path, monkeypatch):
    import database
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    database.Base.metadata.create_all(engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine))
    yield database
    engine.dispose()


def test_submit_feedback_shows_results_and_saves(temp_database):
    app = AppTest.from_file(os.path.join(ROOT, "frontend", "app.py"), default_timeout=120).run()
    assert not app.exception
    app.text_area[0].input("The product is excellent, but the delivery was terrible.")
    app.button[0].click().run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Sentiment"] == "neutral"
    assert metrics["Intent"] == "mixed"
    assert "Topic" in metrics and "Needs Review" in metrics
    saved = temp_database.get_all_feedback()
    assert len(saved) == 1 and saved[0].feedback_type == "mixed"
