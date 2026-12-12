
import os
import sys
from pathlib import Path

import psycopg2
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
SCHEMA_FILE = ROOT / "sql" / "schema.sql"

DATASETS = [
    ("customers", "customers.csv", 5000),
    ("credit_history", "credit_history.csv", 5000),
    ("loan_applications", "loan_applications.csv", 7500),
    ("transactions", "transactions.csv", 40079),
]


def main():
    load_dotenv(ROOT / ".env")

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        sys.exit("ERROR: DATABASE_URL missing in .env")

    if not SCHEMA_FILE.exists() or SCHEMA_FILE.stat().st_size == 0:
        sys.exit("ERROR: sql/schema.sql is missing or empty.")

    for table, filename, expected in DATASETS:
        file_path = DATA_DIR / filename

        if not file_path.exists():
            sys.exit(f"ERROR: Missing dataset: {file_path}")

        if file_path.stat().st_size == 0:
            sys.exit(f"ERROR: Dataset is empty: {filename}")

    print("Connecting to Credora Finance / Neon...")

    conn = psycopg2.connect(database_url)

    try:
        with conn:
            with conn.cursor() as cur:

                # Create database schema
                schema = SCHEMA_FILE.read_text(encoding="utf-8")
                cur.execute(schema)

                print("[OK] Four-table schema created.")

                # Check existing data before importing
                for table, filename, expected in DATASETS:
                    cur.execute(f'SELECT COUNT(*) FROM "{table}"')
                    existing = cur.fetchone()[0]

                    if existing > 0:
                        raise RuntimeError(
                            f"{table} already contains {existing} rows. "
                            "Import stopped to prevent duplicates."
                        )

                # Import CSV datasets
                for table, filename, expected in DATASETS:
                    file_path = DATA_DIR / filename

                    print(f"\nImporting {filename}...")

                    with file_path.open(
                        "r",
                        encoding="utf-8-sig",
                        newline=""
                    ) as csv_file:

                        cur.copy_expert(
                            f'COPY "{table}" FROM STDIN '
                            "WITH (FORMAT CSV, HEADER TRUE)",
                            csv_file
                        )

                    cur.execute(f'SELECT COUNT(*) FROM "{table}"')
                    actual = cur.fetchone()[0]

                    print(f"[OK] {table}: {actual:,} records")

                    if actual != expected:
                        raise RuntimeError(
                            f"{table}: expected {expected}, got {actual}"
                        )

                # Validate foreign-key relationships
                checks = {
                    "credit_history": """
                        SELECT COUNT(*)
                        FROM credit_history ch
                        LEFT JOIN customers c USING (customer_id)
                        WHERE c.customer_id IS NULL
                    """,
                    "loan_applications": """
                        SELECT COUNT(*)
                        FROM loan_applications la
                        LEFT JOIN customers c USING (customer_id)
                        WHERE c.customer_id IS NULL
                    """,
                    "transactions": """
                        SELECT COUNT(*)
                        FROM transactions t
                        LEFT JOIN customers c USING (customer_id)
                        WHERE c.customer_id IS NULL
                    """
                }

                print("\nValidating relationships...")

                for table, query in checks.items():
                    cur.execute(query)
                    orphan_count = cur.fetchone()[0]

                    print(f"[CHECK] {table}: {orphan_count} unmatched")

                    if orphan_count != 0:
                        raise RuntimeError(
                            f"Relationship validation failed: {table}"
                        )

        print("\n" + "=" * 50)
        print("CREDORA FINANCE DATABASE INITIALIZED SUCCESSFULLY")
        print("=" * 50)
        print("Total records imported: 57,579")
        print("All four tables verified.")
        print("All customer relationships verified.")
        print("=" * 50)

    except Exception:
        print("\nDATABASE INITIALIZATION FAILED.")
        print("The current transaction will be rolled back.")
        raise

    finally:
        conn.close()


if __name__ == "__main__":
    main()



# """Initialize Credora Finance PostgreSQL database and load CSV datasets."""

# import os
# import sys
# from pathlib import Path

# import psycopg2
# from dotenv import load_dotenv

# ROOT = Path(__file__).resolve().parents[2]
# DATA_DIR = ROOT / "data" / "raw"
# SCHEMA_FILE = ROOT / "sql" / "schema.sql"

# TABLES = [
#     ("customers", "customers.csv"),
#     ("credit_history", "credit_history.csv"),
#     ("loan_applications", "loan_applications.csv"),
#     ("transactions", "transactions.csv"),
# ]


# def main():
#     load_dotenv(ROOT / ".env")

#     database_url = os.getenv("DATABASE_URL")

#     if not database_url:
#         sys.exit("ERROR: DATABASE_URL not found in .env")

#     # Verify required files before connecting
#     if not SCHEMA_FILE.exists():
#         sys.exit(f"ERROR: Schema file missing: {SCHEMA_FILE}")

#     for table, filename in TABLES:
#         path = DATA_DIR / filename
#         if not path.exists():
#             sys.exit(f"ERROR: Dataset missing: {path}")

#     print("Connecting to Credora Finance database...")

#     conn = psycopg2.connect(database_url)

#     try:
#         conn.autocommit = False

#         with conn.cursor() as cur:

#             # Create tables and indexes
#             schema_sql = SCHEMA_FILE.read_text(encoding="utf-8")
#             cur.execute(schema_sql)
#             conn.commit()

#             print("[OK] Database schema created.")

#             # Check tables before importing
#             for table, filename in TABLES:
#                 cur.execute(
#                     "SELECT COUNT(*) FROM information_schema.tables "
#                     "WHERE table_schema = 'public' AND table_name = %s",
#                     (table,)
#                 )

#                 if cur.fetchone()[0] == 0:
#                     raise RuntimeError(f"Table {table} was not created.")

#                 cur.execute(f'SELECT COUNT(*) FROM "{table}"')
#                 existing = cur.fetchone()[0]

#                 if existing > 0:
#                     raise RuntimeError(
#                         f"{table} already contains {existing} rows. "
#                         "Import stopped to prevent duplicates."
#                     )

#             # Import CSV files
#             for table, filename in TABLES:
#                 file_path = DATA_DIR / filename

#                 print(f"Importing {filename}...")

#                 with file_path.open(
#                     "r",
#                     encoding="utf-8-sig",
#                     newline=""
#                 ) as csv_file:

#                     cur.copy_expert(
#                         f'COPY "{table}" FROM STDIN '
#                         "WITH (FORMAT CSV, HEADER TRUE)",
#                         csv_file
#                     )

#                 conn.commit()

#                 cur.execute(f'SELECT COUNT(*) FROM "{table}"')
#                 count = cur.fetchone()[0]

#                 print(f"[OK] {table}: {count:,} rows")

#             # Validate relationships
#             checks = {
#                 "credit_history_orphans": """
#                     SELECT COUNT(*)
#                     FROM credit_history ch
#                     LEFT JOIN customers c USING (customer_id)
#                     WHERE c.customer_id IS NULL
#                 """,
#                 "loan_application_orphans": """
#                     SELECT COUNT(*)
#                     FROM loan_applications la
#                     LEFT JOIN customers c USING (customer_id)
#                     WHERE c.customer_id IS NULL
#                 """,
#                 "transaction_orphans": """
#                     SELECT COUNT(*)
#                     FROM transactions t
#                     LEFT JOIN customers c USING (customer_id)
#                     WHERE c.customer_id IS NULL
#                 """,
#             }

#             for name, query in checks.items():
#                 cur.execute(query)
#                 result = cur.fetchone()[0]

#                 print(f"[CHECK] {name}: {result}")

#                 if result != 0:
#                     raise RuntimeError(f"Validation failed: {name}")

#         print("\nCredora Finance database initialized successfully!")

#     except Exception:
#         conn.rollback()
#         raise

#     finally:
#         conn.close()


# if __name__ == "__main__":
#     main()
