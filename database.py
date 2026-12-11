"""Safe persistence helpers for the local face-profile database."""

import sqlite3
from contextlib import closing


def InsertOrUpdate(Id, Name, Gender, Occupation, Age, db_path="FaceBase.db"):
    """Insert or update one profile without interpolating untrusted values into SQL."""
    person_id = int(Id)
    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            existing = connection.execute(
                "SELECT 1 FROM People WHERE ID = ?", (person_id,)
            ).fetchone()
            if existing:
                connection.execute(
                    "UPDATE People SET Name = ?, Gender = ?, Occupation = ?, Age = ? WHERE ID = ?",
                    (Name, Gender, Occupation, Age, person_id),
                )
            else:
                connection.execute(
                    "INSERT INTO People (ID, Name, Gender, Occupation, Age) VALUES (?, ?, ?, ?, ?)",
                    (person_id, Name, Gender, Occupation, Age),
                )
