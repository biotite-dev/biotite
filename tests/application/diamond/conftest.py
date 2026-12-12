import pytest
from biotite.application.diamond import DiamondApp
from tests.util import is_not_installed


@pytest.fixture(scope="session")
def diamond_app():
    if is_not_installed("diamond"):
        pytest.skip("DIAMOND is not installed")
    return DiamondApp()
