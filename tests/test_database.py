import sqlite3
import tempfile
import unittest
from pathlib import Path

from database import InsertOrUpdate


class InsertOrUpdateTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = str(Path(self.temp_dir.name) / "profiles.sqlite3")
        with sqlite3.connect(self.database) as connection:
            connection.execute(
                "CREATE TABLE People (ID INTEGER PRIMARY KEY NOT NULL, Name TEXT NOT NULL, Gender TEXT, Occupation TEXT, Age INTEGER)"
            )

    def tearDown(self):
        self.temp_dir.cleanup()

    def fetch(self, person_id):
        with sqlite3.connect(self.database) as connection:
            return connection.execute(
                "SELECT ID, Name, Gender, Occupation, Age FROM People WHERE ID = ?",
                (person_id,),
            ).fetchone()

    def test_insert_keeps_sql_metacharacters_as_literal_data(self):
        name = "O'Reilly'); DROP TABLE People; --"
        InsertOrUpdate(7, name, "F", "Analyst", 31, db_path=self.database)
        self.assertEqual(self.fetch(7), (7, name, "F", "Analyst", 31))
        with sqlite3.connect(self.database) as connection:
            self.assertIsNotNone(connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'People'"
            ).fetchone())

    def test_update_changes_existing_profile_with_literal_values(self):
        with sqlite3.connect(self.database) as connection:
            connection.execute(
                "INSERT INTO People VALUES (?, ?, ?, ?, ?)",
                (7, "Original", "F", "Analyst", 31),
            )
        name = "Updated 'name'"
        InsertOrUpdate(7, name, "X", "Researcher", 32, db_path=self.database)
        self.assertEqual(self.fetch(7), (7, name, "X", "Researcher", 32))
        with sqlite3.connect(self.database) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM People").fetchone()[0], 1)

    def test_non_numeric_id_is_rejected_before_query_execution(self):
        with self.assertRaises(ValueError):
            InsertOrUpdate("1 OR 1=1", "Name", "F", "Role", 20, db_path=self.database)
        with sqlite3.connect(self.database) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM People").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
