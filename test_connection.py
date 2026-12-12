
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found. Check your .env file.")

# Configure PostgreSQL driver
if DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace(
        "postgresql://",
        "postgresql+psycopg://",
        1
    )

try:
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 15}
    )

    with engine.connect() as connection:
        result = connection.execute(
            text("""
                SELECT
                    current_database(),
                    current_user,
                    version()
            """)
        )

        database, user, version = result.fetchone()

        print("\n======================================")
        print("CREDORA FINANCE DATABASE CONNECTION")
        print("======================================")
        print("Status   : CONNECTED SUCCESSFULLY")
        print("Database :", database)
        print("User     :", user)
        print("Version  :", version.split(",")[0])
        print("======================================")

    engine.dispose()

except Exception as error:
    print("\nDATABASE CONNECTION FAILED")
    print("Error:", error)
