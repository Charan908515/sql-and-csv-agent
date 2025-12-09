# Data Analyst Agent

A multi-agent system for analyzing CSV files and SQL databases using LangChain and LangGraph.

## Overview

This intelligent agent system can:
- **Upload and analyze CSV files** through the web interface
- **Query SQLite databases** from local .db files
- **Connect to MySQL databases** with full credential support
- **Coordinate between multiple specialized agents**
- **Provide comprehensive answers** by combining results from different data sources
- **Generate visualizations** with matplotlib and seaborn
- **Interactive chat interface** with file management

## Architecture

The system consists of:

1. **CSV Agent**: Handles CSV file operations (reading, aggregating, visualizing)
2. **SQL Agent**: Handles SQL database operations (queries, schema inspection)
3. **Supervisor Agent**: Coordinates the CSV and SQL agents to handle complex queries
4. **Task Runner**: Executes the plan created by the supervisor
5. **Combine Results**: Synthesizes results from multiple agents

## Files Created from Notebook

- `config.py`: Configuration file with API keys and settings
- `agent.py`: Main agent implementation with CSV, SQL, and supervisor agents
- `app.py`: Streamlit web interface
- `requirements.txt`: Python dependencies

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

The `config.py` file contains API keys for:
- **Groq**: Multiple keys for different models (Llama, Qwen, DeepSeek)
- **Google Gemini**: Multiple API keys for Gemini 2.5 Flash

**Important**: Update these keys with your own API keys before running.

### 3. Prepare Your Data

#### Option A: Use Streamlit File Uploader (Recommended)
- Simply run the Streamlit app and use the file upload widget
- Upload CSV files directly through the interface
- Configure SQLite or MySQL connection in the sidebar

#### Option B: Use Local Files
The system can also use local files:
- **CSV files** in: `C:/Users/nchar/OneDrive/Desktop/fine_tuned-chatbot/csv_files`
- **SQL databases** in: `./sql_files/`

Update the paths in `config.py` if needed:
```python
CSV_FOLDER = "path/to/your/csv/files"
SQL_FOLDER = "path/to/your/sql/files"
```

### 4. Configure Database (If Using MySQL)

In `config.py`, update the MySQL configuration:
```python
MYSQL_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "your_username",
    "password": "your_password",
    "database": "your_database"
}
```

Or use the Streamlit interface to enter credentials dynamically.

## Usage

### Option 1: Streamlit Web Interface (Recommended)

Run the Streamlit app for an interactive chat interface:

```bash
streamlit run app.py
```

This will open a web browser with:
- **CSV File Uploader**: Upload multiple CSV files
- **Database Selector**: Choose SQLite or MySQL
- **MySQL Connection Form**: Enter credentials dynamically
- **Chat Interface**: Ask questions about your data
- **File Management**: Delete uploaded files
- **Test Connection**: Verify database connectivity
- **Visualization Display**: See generated plots
- **Session Management**: Maintain conversation history
- **Example Queries**: Quick start templates

### Option 2: Python Script

Use the agent directly in Python:

```python
from agent import process_query

# Ask a question
result = process_query("What are the columns in employees.csv?")
print(result)

# Complex query involving both CSV and SQL
result = process_query(
    "Compare the average salary from employees.csv and the SQL database"
)
print(result)
```

## Example Queries

### CSV Queries
```
- "What columns are in the employees.csv file?"
- "Calculate the average salary from the employees.csv"
- "Show me the first 5 rows of employee_details.csv"
- "Count employees by department in employee_details.csv"
```

### SQL Queries
```
- "Show me the schema of the employees database"
- "What tables exist in employees.db?"
- "Get the average salary from the employees table"
```

### Combined Queries
```
- "Compare average salaries between CSV and SQL sources"
- "Which has more employees, the CSV file or the database?"
- "Analyze salary statistics from both data sources"
```

## Features

### CSV Agent Tools
- `get_csv_data_info`: Get DataFrame info
- `get_data_columns`: List columns
- `get_data_shape`: Get dimensions
- `get_data_head`: View first rows
- `aggregate_column`: Calculate aggregations (mean, sum, max, min)
- `group_and_aggregate`: Group by and aggregate
- `visualize_data`: Create plots (histogram, box, scatter, etc.)

### SQL Agent Tools (SQLite & MySQL)
- `connect_to_sql`: Connect to database (SQLite or MySQL)
- `get_sql_schema`: List tables and columns
- `execute_sql_query`: Run SQL queries
- `get_table_columns`: Get column names
- `get_table_row_count`: Count rows

**Note**: All SQL tools now support both SQLite and MySQL through the `DatabaseConnection` factory class.

### Supervisor Features
- Break down complex queries into subtasks
- Coordinate between CSV and SQL agents
- Combine results from multiple sources
- Maintain conversation history
- Handle multi-step analysis workflows

## Configuration Options

Edit `config.py` to customize:

```python
# Enable/disable verbose logging
ENABLE_VERBOSE_LOGGING = True

# Maximum iterations for agents
MAX_AGENT_ITERATIONS = 15

# Enable conversation memory
MEMORY_ENABLED = True

# Visualization output folder
VISUALIZATION_FOLDER = "visualizations"
```

## Troubleshooting

### API Key Issues
- Make sure you have valid API keys in `config.py`
- The system uses multiple keys for load balancing
- Check API quotas if you encounter rate limits

### File Path Issues
- Verify CSV and SQL folder paths in `config.py`
- Use absolute paths to avoid ambiguity
- Ensure files exist before querying

### Agent Errors
- Check the console output for detailed error messages
- Enable verbose logging: `ENABLE_VERBOSE_LOGGING = True`
- Verify your data files are accessible

## How It Works

1. **User submits a query** through the Streamlit interface or Python script

2. **Supervisor analyzes the query** and creates a plan with subtasks for each agent

3. **Task Runner executes the plan** step by step:
   - CSV agent handles CSV-related tasks
   - SQL agent handles database queries
   - Results are collected

4. **Combine Results agent** synthesizes outputs from both agents

5. **Final answer** is returned to the user

## Architecture Diagram

```
User Query
    ↓
Supervisor Agent (Gemini)
    ↓
Task Runner (Redirector)
    ↓
┌────────────────────┬────────────────────┐
│   CSV Agent        │   SQL Agent        │
│   (Gemini)         │   (Gemini)         │
│                    │                    │
│   • Read files     │   • Query DB       │
│   • Aggregate      │   • Get schema     │
│   • Visualize      │   • Execute SQL    │
└────────────────────┴────────────────────┘
    ↓                        ↓
         Combine Results
              ↓
         Final Answer
```

## Dependencies

Key libraries:
- **langchain**: Framework for LLM applications
- **langgraph**: Multi-agent orchestration
- **langchain-groq**: Groq LLM integration
- **langchain-google-genai**: Google Gemini integration
- **streamlit**: Web interface
- **pandas**: Data manipulation
- **matplotlib/seaborn**: Visualization
- **sqlalchemy**: Database connectivity

## Notes

- The system maintains conversation history for context
- Visualizations are saved to the `visualizations/` folder
- Each query can trigger multiple agent interactions
- The supervisor agent decides which agents to use and how to combine results

## License

This project was created from a Jupyter notebook and adapted for production use.

## Support

For issues or questions, refer to the original notebook: `data_analyst_final.ipynb`
