import os
import pandas as pd
from pymongo import MongoClient
from dotenv import load_dotenv
from pymongo.errors import ServerSelectionTimeoutError

# -------------------------------
# LOAD ENV VARIABLES
# -------------------------------
load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "equilend")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "applications")

# -------------------------------
# CONNECT TO MONGODB
# -------------------------------
def connect_to_mongo():
    try:
        client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=5000
        )
        client.server_info()  # Test connection
        print("✅ Connected to MongoDB Atlas")
        return client
    except ServerSelectionTimeoutError:
        print("❌ Connection failed (timeout)")
        return None

# -------------------------------
# FETCH DATA WITH PAGINATION
# -------------------------------
def fetch_data(collection, batch_size=100):
    total = collection.count_documents({})
    print(f"📊 Total records: {total}")

    all_data = []

    for i in range(0, total, batch_size):
        try:
            cursor = collection.find().skip(i).limit(batch_size)
            batch = list(cursor)
            print(f"Fetched: {i} → {i + len(batch)}")
            all_data.extend(batch)
        except Exception as e:
            print(f"⚠️ Error at batch {i}: {e}")

    return all_data

# -------------------------------
# CONVERT BSON → DATAFRAME
# -------------------------------
def convert_to_dataframe(data):
    if not data:
        print("⚠️ No data found")
        return pd.DataFrame()

    df = pd.DataFrame(data)

    # Remove MongoDB internal ID
    if "_id" in df.columns:
        df.drop("_id", axis=1, inplace=True)

    return df

# -------------------------------
# MAIN FUNCTION
# -------------------------------
def load_data_from_mongo():
    client = connect_to_mongo()
    if client is None:
        return pd.DataFrame()

    db = client[DB_NAME]
    collection = db[COLLECTION_NAME]

    raw_data = fetch_data(collection)
    df = convert_to_dataframe(raw_data)

    return df

# -------------------------------
# TEST RUN
# -------------------------------
if __name__ == "__main__":
    df = load_data_from_mongo()
    print(df.head())


