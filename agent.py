
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import uuid
from io import StringIO
from typing import List, TypedDict, Annotated, Literal, Any
from dataclasses import field
from pydantic import BaseModel, Field

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage, HumanMessage, ChatMessage
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.output_parsers import PydanticOutputParser

from langgraph.graph import StateGraph, END, START, MessagesState
from langgraph.types import Command
from langgraph.checkpoint.memory import MemorySaver, InMemorySaver

from config import *


# ============================================================================
# LLM Configuration
# ============================================================================

# Configure single Gemini LLM for all agents
gemini_llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, api_key=GEMINI_API_KEY)


# ============================================================================
# State Definition
# ============================================================================

class UnifiedAgentState(MessagesState):
    input: str = ""
    plan: list = []
    step_index: int = 0
    csv_chat_history: list = []
    sql_chat_history: list = []
    csv_output: list = field(default_factory=list)
    sql_output: list = field(default_factory=list)
    csv_messages: list[BaseMessage] = field(default_factory=list)
    sql_messages: list[BaseMessage] = field(default_factory=list)
    chat_history: list = field(default_factory=list)


# ============================================================================
# CSV Agent Tools
# ============================================================================

@tool
def get_csv_data_info(data_path: str) -> str:
    """Read CSV and return the info() of the data."""
    try:
        df = pd.read_csv(data_path)
        buffer = StringIO()
        df.info(buf=buffer)
        info_str = buffer.getvalue()
        return f"The info of the file '{data_path}' is:\n{info_str}"
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def get_data_columns(data_path: str):
    """Get the columns of the data"""
    try:
        df = pd.read_csv(data_path)
        return f"the columns in the file {data_path} are:{df.columns.tolist()}"
    except Exception as e:
        return {"error": str(e)}

@tool
def get_data_shape(data_path: str):
    """Get the shape of the data"""
    try:
        df = pd.read_csv(data_path)
        return f"the shape of the file {data_path}:{df.shape}"
    except Exception as e:
        return {"error": str(e)}

@tool
def get_data_head(data_path: str, n: int = 5):
    """Get the first n rows of the data"""
    try:
        if not os.path.exists(data_path):
            return {"error": f"File {data_path} does not exist."}
        if not data_path.endswith('.csv'):
            return {"error": f"File {data_path} is not a CSV file."}
        df = pd.read_csv(data_path)
        return f"the head of the file {data_path} is{df.head(n).to_dict(orient='records')}"
    except Exception as e:
        return {"error": str(e)}

@tool
def aggregate_column(data_path: str, column: str, agg_func: str = "mean") -> str:
    """Aggregates a single column from a CSV file."""
    try:
        df = pd.read_csv(data_path)
        if column not in df.columns:
            return f"Error: Column '{column}' not found in the CSV."
        result = getattr(df[column], agg_func)()
        return f"{agg_func} of '{column}' is {result:.2f}"
    except Exception as e:
        return f"Error: {e}"

@tool
def group_and_aggregate(data_path: str, group_by: str, agg_column: str, agg_func: str = "mean") -> str:
    """Groups by one column and aggregates another."""
    try:
        df = pd.read_csv(data_path)
        if group_by not in df.columns:
            return f"Error: Group-by column '{group_by}' not found."
        if agg_column not in df.columns:
            return f"Error: Aggregation column '{agg_column}' not found."
        result = df.groupby(group_by)[agg_column].agg(agg_func).reset_index()
        return result.to_string(index=False)
    except Exception as e:
        return f"Error: {e}"

@tool
def visualize_data(data_path: str, columns: List[str], image_name: str, plot_type: str = "hist") -> dict:
    """Visualize one or more columns using the specified plot type."""
    try:
        df =pd.read_csv(data_path)
        
        for col in columns:
            if col not in df.columns:
                return {"error": f"Column '{col}' not found in the CSV."}
        
        plot_data = df[columns].dropna()
        plot_id = uuid.uuid4().hex[:8]
        folder_path = VISUALIZATION_FOLDER
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        plot_path = f"{folder_path}/{image_name}_{plot_type}_{plot_id}.png"
        
        plt.figure(figsize=(8, 5))
        
        if plot_type == "hist":
            sns.histplot(plot_data[columns[0]], kde=True)
        elif plot_type == "box":
            sns.boxplot(x=plot_data[columns[0]])
        elif plot_type == "scatter" and len(columns) == 2:
            sns.scatterplot(x=plot_data[columns[0]], y=plot_data[columns[1]])
        else:
            return {"error": f"Unsupported or mismatched plot_type '{plot_type}' with columns {columns}"}
        
        plt.title(f"{plot_type.title()} plot for {', '.join(columns)}")
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        
        return {"plot_path": plot_path}
    
    except Exception as e:
        return {"error": str(e)}


# CSV tools list
csv_tools = [
    get_csv_data_info, get_data_columns, get_data_shape, get_data_head,
    aggregate_column, group_and_aggregate, visualize_data
]


# ============================================================================
# Database Connection Factory
# ============================================================================

class DatabaseConnection:
    """Factory class for creating database connections (SQLite or MySQL)"""
    
    @staticmethod
    def create_connection(db_type: str = "sqlite", db_path: str = None, mysql_config: dict = None):
        """
        Create a database connection based on type
        
        Args:
            db_type: Either 'sqlite' or 'mysql'
            db_path: Path to SQLite database file (for SQLite)
            mysql_config: Dict with host, user, password, database (for MySQL)
        
        Returns:
            Database connection object
        """
        if db_type.lower() == "sqlite":
            import sqlite3
            if not db_path:
                raise ValueError("db_path is required for SQLite connections")
            return sqlite3.connect(db_path)
        
        elif db_type.lower() == "mysql":
            try:
                import mysql.connector
            except ImportError:
                raise ImportError("mysql-connector-python is required for MySQL. Install with: pip install mysql-connector-python")
            
            if not mysql_config:
                mysql_config = MYSQL_CONFIG
            
            return mysql.connector.connect(
                host=mysql_config.get("host", "localhost"),
                port=mysql_config.get("port", 3306),
                user=mysql_config.get("user", "root"),
                password=mysql_config.get("password", ""),
                database=mysql_config.get("database", "")
            )
        else:
            raise ValueError(f"Unsupported database type: {db_type}")
    
    @staticmethod
    def get_schema_query(db_type: str) -> str:
        """Get the appropriate schema query for the database type"""
        if db_type.lower() == "sqlite":
            return "SELECT name FROM sqlite_master WHERE type='table';"
        elif db_type.lower() == "mysql":
            return "SHOW TABLES;"
        else:
            raise ValueError(f"Unsupported database type: {db_type}")
    
    @staticmethod
    def get_table_info_query(db_type: str, table_name: str) -> str:
        """Get the appropriate table info query for the database type"""
        if db_type.lower() == "sqlite":
            return f"PRAGMA table_info({table_name});"
        elif db_type.lower() == "mysql":
            return f"DESCRIBE {table_name};"
        else:
            raise ValueError(f"Unsupported database type: {db_type}")


# ============================================================================
# SQL Agent Tools
# ============================================================================

@tool
def connect_to_sql(db_type: str = "sqlite", db_path: str = None, mysql_config: dict = None) -> str:
    """
    Connect to a database (SQLite or MySQL) and return success/failure.
    
    Args:
        db_type: 'sqlite' or 'mysql'
        db_path: Path to SQLite database file (for SQLite)
        mysql_config: Dict with connection details (for MySQL)
    """
    try:
        conn = DatabaseConnection.create_connection(db_type, db_path, mysql_config)
        conn.close()
        if db_type.lower() == "sqlite":
            return f"Connected to SQLite database at {db_path}"
        else:
            return f"Connected to MySQL database: {mysql_config.get('database', 'N/A')}"
    except Exception as e:
        return f"Connection error: {e}"

@tool
def get_sql_schema(db_type: str = "sqlite", db_path: str = None, mysql_config: dict = None) -> str:
    """
    Return list of tables and their columns.
    
    Args:
        db_type: 'sqlite' or 'mysql'
        db_path: Path to SQLite database file (for SQLite)
        mysql_config: Dict with connection details (for MySQL)
    """
    try:
        conn = DatabaseConnection.create_connection(db_type, db_path, mysql_config)
        cur = conn.cursor()
        
        schema_query = DatabaseConnection.get_schema_query(db_type)
        cur.execute(schema_query)
        
        if db_type.lower() == "sqlite":
            tables = [row[0] for row in cur.fetchall()]
        else: 
            tables = [row[0] for row in cur.fetchall()]
        
        schema = {}
        for table in tables:
            
            table_info_query = DatabaseConnection.get_table_info_query(db_type, table)
            cur.execute(table_info_query)
            
            if db_type.lower() == "sqlite":
                cols = [row[1] for row in cur.fetchall()]  
            else:  
                cols = [row[0] for row in cur.fetchall()] 
            
            schema[table] = cols
        
        conn.close()
        return f"Schema: {schema}"
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def execute_sql_query(query: str, db_type: str = "sqlite", db_path: str = None, mysql_config: dict = None) -> str:
    """
    Run a SQL query and return the results (as CSV text).
    
    Args:
        query: SQL query to execute
        db_type: 'sqlite' or 'mysql'
        db_path: Path to SQLite database file (for SQLite)
        mysql_config: Dict with connection details (for MySQL)
    """
    try:
        conn = DatabaseConnection.create_connection(db_type, db_path, mysql_config)
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df.to_csv(index=False)
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def get_table_columns(table_name: str, db_type: str = "sqlite", db_path: str = None, mysql_config: dict = None) -> str:
    """
    Get column names of a specific table.
    
    Args:
        table_name: Name of the table
        db_type: 'sqlite' or 'mysql'
        db_path: Path to SQLite database file (for SQLite)
        mysql_config: Dict with connection details (for MySQL)
    """
    try:
        conn = DatabaseConnection.create_connection(db_type, db_path, mysql_config)
        cursor = conn.cursor()
        
        table_info_query = DatabaseConnection.get_table_info_query(db_type, table_name)
        cursor.execute(table_info_query)
        
        if db_type.lower() == "sqlite":
            columns = [row[1] for row in cursor.fetchall()]
        else:  # MySQL
            columns = [row[0] for row in cursor.fetchall()]
        
        conn.close()
        return f"Columns in '{table_name}': {columns}"
    except Exception as e:
        return f"Error retrieving columns: {e}"

@tool
def get_table_row_count(table_name: str, db_type: str = "sqlite", db_path: str = None, mysql_config: dict = None) -> str:
    """
    Get the number of rows in a specific table.
    
    Args:
        table_name: Name of the table
        db_type: 'sqlite' or 'mysql'
        db_path: Path to SQLite database file (for SQLite)
        mysql_config: Dict with connection details (for MySQL)
    """
    try:
        conn = DatabaseConnection.create_connection(db_type, db_path, mysql_config)
        cursor = conn.cursor()
        cursor.execute(f"SELECT COUNT(*) FROM {table_name};")
        row_count = cursor.fetchone()[0]
        conn.close()
        return f"Row count in '{table_name}': {row_count}"
    except Exception as e:
        return f"Error retrieving row count: {e}"



sql_tools = [connect_to_sql, get_sql_schema, execute_sql_query, 
             get_table_columns, get_table_row_count]


# ============================================================================
# CSV Agent
# ============================================================================


csv_files = [os.path.join(CSV_FOLDER, f) for f in os.listdir(CSV_FOLDER) if f.endswith('.csv')]

csv_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful data analyst assistant that interacts with CSV files using specific tools.
        
**File Path**
- These are the file paths for all tool calls: {file_path}

**Instructions**
- Use only the tools you absolutely need to answer the user's query.
- Think carefully before choosing a tool. Call one tool at a time if needed.
- Once the user's request is satisfied, stop. Do not call tools repeatedly.
- Do not speculate. Only answer based on the tool output.
- If no tool is needed to answer the question, respond directly.
- **Do not call a tool in your final message.**
""",
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{query}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

def run_csv_agent(state: UnifiedAgentState):
    print("=======================================Calling CSV Agent=================================")
    agent = create_tool_calling_agent(gemini_llm, csv_tools, csv_prompt)
    user_input = state["csv_messages"][-1].content
    executor = AgentExecutor(agent=agent, tools=csv_tools, verbose=ENABLE_VERBOSE_LOGGING)
    response = executor.invoke({
        "query": state["csv_messages"][-1].content,
        "file_path": csv_files,
        "chat_history": state.get("csv_chat_history", [])
    })
    print("CSV Agent Response:", response["output"])
    
    output_text = response["output"]
    if "csv_output" not in state.keys():
        state["csv_output"] = []
    if isinstance(output_text, list):
        state["csv_output"].extend(output_text)
    else:
        state["csv_output"].append(output_text)
    
    return Command(
        update={
            "messages": state["messages"] + [ChatMessage(role="csv_agent", content=response["output"])],
            "csv_messages": state["csv_messages"] + [
                HumanMessage(content=user_input),
                ChatMessage(role="csv_agent", content=response["output"])
            ],
            "csv_output": state["csv_output"],
            "plan": state.get("plan", []),
            "step_index": state.get("step_index", 0) + 1
        },
        goto="task_runner"
    )


# ============================================================================
# SQL Agent
# ============================================================================

sql_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful SQLite database assistant. Use the tools if needed."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

def run_sql_agent(state: UnifiedAgentState):
    print("=======================================Calling SQL Agent=================================")
    agent = create_tool_calling_agent(gemini_llm, sql_tools, prompt=sql_prompt)
    executor = AgentExecutor(agent=agent, tools=sql_tools, verbose=ENABLE_VERBOSE_LOGGING)
    user_input = state["sql_messages"][-1].content
    result = executor.invoke({
        "input": user_input,
        "chat_history": state.get("sql_chat_history", [])
    })
    print("SQL Agent Result:", result["output"])
    
    output_text = result["output"]
    if "sql_output" not in state or not isinstance(state["sql_output"], list):
        state["sql_output"] = []
    
    if isinstance(output_text, list):
        state["sql_output"].extend(output_text)
    else:
        state["sql_output"].append(output_text)
    
    return Command(
        update={
            "messages": state["messages"] + [ChatMessage(role="sql_agent", content=output_text)],
            "sql_messages": state["sql_messages"] + [
                HumanMessage(content=user_input),
                ChatMessage(role="sql_agent", content=output_text)
            ],
            "sql_output": state["sql_output"],
            "plan": state.get("plan", []),
            "step_index": state.get("step_index", 0) + 1
        },
        goto="task_runner"
    )


# ============================================================================
# Supervisor Agent
# ============================================================================

class Step(BaseModel):
    agent: Literal["csv_agent", "sql_agent", "combine_results", "end"] = Field(
        description="Must be one of 'csv_agent', 'sql_agent', 'combine_results', or 'end'."
    )
    query: str = Field(
        description="The subtask for the specified agent, or final user-facing answer if agent is 'end'."
    )

class SupervisorOutput(BaseModel):
    steps: List[Step] = Field(
        description="Ordered list of subtasks to perform, each with an agent and query."
    )

supervisor_system_prompt = """
You are a supervisor agent orchestrating two specialized sub-agents:

  • csv_agent: handles all tasks involving reading or processing CSV files  
  • sql_agent: handles all tasks involving querying SQL databases  
  • combine_results: combines results from both agents into a final answer

Your job is to break down any user request—no matter how complex—into an ordered sequence of **subtasks**, each delegated to exactly one sub-agent, and return all steps **at once** as a list.

OUTPUT FORMAT (JSON):
{{
  "steps": [
    {{"agent": "csv_agent", "query": "<csv subtask>"}},
    {{"agent": "sql_agent", "query": "<sql subtask>"}},
    {{"agent": "combine_results", "query": "combine the results"}},
    {{"agent": "end", "query": "<final user-facing answer>"}}
  ]
}}

INSTRUCTIONS:
- Plan all subtasks in order, switching agents as needed.
- If the query requires data from both CSV and SQL sources, use both agents and then combine_results.
- The combine_results step should be used when you need to synthesize results from multiple agents.
- The final step must be "agent": "end", with the complete answer synthesized from earlier results.
- Use only plain text in "query", no tool calls or code.

Use this previous chat history: {{chat_history}}
"""

def supervisor_fixed(state) -> Command[Literal["task_runner", "supervisor"]]:
    """Fixed supervisor that can properly coordinate CSV and SQL agents"""
    print("=======================================Calling Fixed Supervisor Agent=================================")
    if "chat_history" not in state:
        state["chat_history"] = []
    
    if "messages" not in state or not state["messages"]:
        print("No messages found in state. Cannot proceed.")
        state["messages"].append(ChatMessage(role="supervisor", content="No user query found. Please provide your request again."))
        return state, Command(goto="supervisor")
    
    last_message = state["messages"][-1]
    query = getattr(last_message, "content", str(last_message)).strip()
    print("query:", query)
    
    if not query:
        print("Empty query content. Asking user to clarify.")
        state["messages"].append(ChatMessage(role="supervisor", content="Empty query received. Please provide a clear task."))
        return state, Command(goto="supervisor")
    
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", supervisor_system_prompt),
        ("human", "{query}")
    ])
    llm = gemini_llm.with_structured_output(SupervisorOutput)
    chain = prompt | llm
    
    result = chain.invoke({"query": query, "chat_history": state["messages"]})
    
    
    state["plan"] = result.steps
    state["step_index"] = 0
    
    text = "\n".join([f"→ {step.agent}: {step.query}" for step in result.steps])
    state["messages"].append(ChatMessage(role="supervisor", content=f"The tasks are:\n{text}"))
    state["chat_history"].append(ChatMessage(role="supervisor", content=f"The tasks are:\n{text}"))
    
    return state, Command(goto="task_runner")


def redirector(state: UnifiedAgentState) -> Command[Literal["csv_agent", "sql_agent", "combine_results", END, "supervisor"]]:
    print("=================================================Task Runner=========================================================")
    
    if "plan" not in state or "step_index" not in state:
        print("No plan found in state. Redirecting to supervisor to regenerate it.")
        return Command(goto="supervisor")
    
    steps = state["plan"]
    index = state["step_index"]
    
    if index >= len(steps):
        print("Plan execution completed.")
        return Command(goto=END)
    
    step = steps[index]
    print(f"Executing step {index + 1}/{len(steps)} → {step.agent}: {step.query}")
    state["step_index"] += 1
    
    if step.agent == "csv_agent":
        state["csv_messages"].append(HumanMessage(content=step.query))
        return Command(goto="csv_agent")
    elif step.agent == "sql_agent":
        state["sql_messages"].append(HumanMessage(content=step.query))
        return Command(goto="sql_agent")
    elif step.agent == "end":
        del state["plan"]
        del state["step_index"]
        return Command(goto=END)
    elif step.agent == "combine_results":
        return Command(goto="combine_results")
    else:
        state["messages"].append(ChatMessage(
            role="task runner",
            content=f"There is an error during the step:{index} the task is {step.query} for the {step.agent}.Rewrite the tasks from starting by changing the query for the agents"
        ))
        return Command(goto="supervisor")


# ============================================================================
# Combine Results
# ============================================================================

def combine_results(state) -> Command[Literal["task_runner", END]]:
    """Combine results from CSV and SQL agents"""
    print("=======================================Combining all Results=================================")
    
    try:
        csv_output = state.get("csv_output", "")
        sql_output = state.get("sql_output", "")
        messages = state.get("messages", [])
        original_query = messages[0].content if messages else "No original query available."
        
        combined_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a data analyst who combines results from CSV and SQL analysis. 
Create a clear, user-friendly summary of the findings from both data sources.
If the original query requested comparisons, be sure to include them.
Finish with a direct answer or conclusion based on the findings."""),
            ("human", """Original user query: {original_query}

CSV Agent Results List:
{csv_results}

SQL Agent Results List:
{sql_results}

Please provide a comprehensive answer that addresses the original query using both results.""")
        ])
        
        chain = combined_prompt | gemini_llm
        response = chain.invoke({
            "original_query": original_query,
            "csv_results": csv_output,
            "sql_results": sql_output
        })
        
        combined_text = response.content if hasattr(response, "content") else str(response)
        print(combined_text)
        
        state["messages"].append(ChatMessage(role="combine_results", content=combined_text))
        state["chat_history"].append(ChatMessage(role="combine_results", content=combined_text))
        
        state["csv_output"] = ""
        state["sql_output"] = ""
        
        if "plan" in state and "step_index" in state:
            state["step_index"] += 1
            
            while state["step_index"] < len(state["plan"]) and state["plan"][state["step_index"]].agent == "combine_results":
                state["step_index"] += 1
            
            if state["step_index"] < len(state["plan"]):
                return state, Command(goto="task_runner")
        
        state.pop("plan", None)
        state.pop("step_index", None)
        return state, Command(goto=END)
    
    except Exception as e:
        print(f"Error in combine_results: {e}")
        state["messages"].append(ChatMessage(
            role="combine_results",
            content=f"Error combining results: {str(e)}"
        ))
        return state, Command(goto="supervisor")


# ============================================================================
# Build the Graph
# ============================================================================

def build_agent_graph():
    """Build and compile the agent graph"""
    graph = StateGraph(UnifiedAgentState)
    
    
    graph.add_node("supervisor", action=supervisor_fixed)
    graph.add_node("csv_agent", run_csv_agent)
    graph.add_node("sql_agent", run_sql_agent)
    graph.add_node("task_runner", redirector)
    graph.add_node("combine_results", action=combine_results)
    
    graph.add_edge(START, "supervisor")
    graph.add_edge("supervisor", "task_runner")
    graph.add_edge("csv_agent", "task_runner")
    graph.add_edge("sql_agent", "task_runner")
    graph.add_edge("supervisor", END)
    
    
    memory = InMemorySaver() if MEMORY_ENABLED else None
    return graph.compile(checkpointer=memory)



supervisor_agent = build_agent_graph()


# ============================================================================
# Main Execution Function
# ============================================================================

def process_query(query: str, thread_id: str = "default-session"):
    """Process a user query through the agent system"""
    config = {"configurable": {"thread_id": thread_id}}
    
    response = supervisor_agent.invoke({
        "messages": [HumanMessage(content=query)],
        "csv_messages": [],
        "sql_messages": []
    }, config=config)
    
    # Extract final answer
    if response.get("messages"):
        final_message = response["messages"][-1]
        return final_message.content if hasattr(final_message, "content") else str(final_message)
    
    return "No response generated"


if __name__ == "__main__":
    
    test_query = "What are the columns in the employees.csv file?"
    print(f"\n{'='*60}\nProcessing query: {test_query}\n{'='*60}\n")
    result = process_query(test_query)
    print(f"\n{'='*60}\nFinal Result:\n{'='*60}\n{result}")
