import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import main  # noqa: E402
from db import Database  # noqa: E402


@pytest.fixture(autouse=True)
def isolate_test_database(tmp_path: Path):
    """Ensure every test uses an isolated temporary SQLite DB instead of ./extractions.db."""
    db_file = tmp_path / "test_extractions.db"
    test_db_url = f"sqlite:///{db_file.as_posix()}"
    original_url = main.settings.database_url
    original_db = main.db

    main.settings.database_url = test_db_url
    main.db = Database(test_db_url)
    main.db.create_tables()
    try:
        yield
    finally:
        if main.db is not None:
            main.db.dispose()
        main.settings.database_url = original_url
        main.db = original_db
