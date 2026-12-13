import pytest

from agentic_recipe.recipe_agent_v3.recipe_agent.demo import build_demo_store


@pytest.fixture
def store():
    db = build_demo_store()
    try:
        yield db
    finally:
        db.close()
