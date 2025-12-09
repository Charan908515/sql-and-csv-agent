import os
from typing import List
import dotenv
dotenv.load_dotenv()


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-2.5-flash"


CSV_FOLDER = "C:/Users/nchar/OneDrive/Desktop/fine_tuned-chatbot/csv_files"
SQL_FOLDER = "./sql_files"


VISUALIZATION_FOLDER = "visualizations"


MYSQL_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "",
    "database": "data_analyst_db"
}


ENABLE_VERBOSE_LOGGING = True
MAX_AGENT_ITERATIONS = 15


MEMORY_ENABLED = True

TEMP_UPLOAD_FOLDER = "./temp_uploads"
MAX_UPLOAD_SIZE_MB = 200
