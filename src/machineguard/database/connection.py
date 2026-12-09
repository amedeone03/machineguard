from dataclasses import asdict

import psycopg

from machineguard.settings import database_settings


def get_connection():
    """Return a connection for use in a committing, closing context manager."""
    return psycopg.connect(**asdict(database_settings()), connect_timeout=5, autocommit=False)
