
import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

print("Starting Credora Finance Python EDA...")

# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError(
        "DATABASE_URL not found. Check your .env file."
    )

# Create database connection
engine = create_engine(DATABASE_URL)

# Test connection
with engine.connect() as connection:
    result = connection.execute(text("SELECT version();"))
    print("\nDatabase connection successful!")
    print(result.fetchone()[0])

# Load all four tables
tables = [
    "customers",
    "credit_history",
    "loan_applications",
    "transactions"
]

dataframes = {}

for table in tables:
    print(f"\nLoading {table}...")

    dataframes[table] = pd.read_sql(
        text(f'SELECT * FROM "{table}"'),
        engine
    )

    print("Shape:", dataframes[table].shape)
    print(dataframes[table].head(3))

print("\nAll four tables loaded successfully!")

engine.dispose()
