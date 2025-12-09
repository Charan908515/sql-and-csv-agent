
import streamlit as st
import os
import shutil
from agent import process_query
from config import VISUALIZATION_FOLDER, TEMP_UPLOAD_FOLDER, MAX_UPLOAD_SIZE_MB

# Create temp upload folder if it doesn't exist
if not os.path.exists(TEMP_UPLOAD_FOLDER):
    os.makedirs(TEMP_UPLOAD_FOLDER)

# Page configuration
st.set_page_config(
    page_title="Data Analyst Agent",
    page_icon="📊",
    layout="wide"
)

# Title and description
st.title("📊 Data Analyst Agent")
st.markdown("""
This intelligent agent can analyze **CSV files** and **SQL databases** (SQLite & MySQL) to answer your data questions.
Upload your CSV files or connect to a database, then ask questions!
""")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []
if "db_type" not in st.session_state:
    st.session_state.db_type = "sqlite"
if "db_config" not in st.session_state:
    st.session_state.db_config = {}

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Session ID
    session_id = st.text_input("Session ID", value="default-session", 
                                help="Unique identifier for conversation memory")
    
    st.markdown("---")
    
    # CSV File Upload
    st.subheader("📁 CSV File Upload")
    uploaded_files = st.file_uploader(
        "Upload CSV files",
        type=["csv"],
        accept_multiple_files=True,
        help=f"Maximum {MAX_UPLOAD_SIZE_MB}MB per file"
    )
    
    # Handle file uploads
    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_path = os.path.join(TEMP_UPLOAD_FOLDER, uploaded_file.name)
            
            # Save uploaded file
            if uploaded_file.name not in [f["name"] for f in st.session_state.uploaded_files]:
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                st.session_state.uploaded_files.append({
                    "name": uploaded_file.name,
                    "path": file_path
                })
    
    # Display uploaded files
    if st.session_state.uploaded_files:
        st.success(f"✅ {len(st.session_state.uploaded_files)} file(s) uploaded")
        for file in st.session_state.uploaded_files:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.text(f"• {file['name']}")
            with col2:
                if st.button("🗑️", key=f"delete_{file['name']}"):
                    # Remove file from disk and session
                    if os.path.exists(file['path']):
                        os.remove(file['path'])
                    st.session_state.uploaded_files.remove(file)
                    st.rerun()
    
    st.markdown("---")
    
    # Database Configuration
    st.subheader("🗄️ Database Configuration")
    
    db_type = st.radio(
        "Database Type",
        ["SQLite", "MySQL"],
        help="Select your database type"
    )
    st.session_state.db_type = db_type.lower()
    
    if db_type == "SQLite":
        st.info("📌 SQLite Configuration")
        db_file = st.text_input(
            "Database File Path",
            value="./sql_files/employees.db",
            help="Path to your .db file"
        )
        st.session_state.db_config = {
            "type": "sqlite",
            "db_path": db_file
        }
        
    else:  # MySQL
        st.info("📌 MySQL Configuration")
        with st.expander("MySQL Connection Details", expanded=True):
            mysql_host = st.text_input("Host", value="localhost")
            mysql_port = st.number_input("Port", value=3306, min_value=1, max_value=65535)
            mysql_user = st.text_input("Username", value="root")
            mysql_password = st.text_input("Password", type="password")
            mysql_database = st.text_input("Database Name", value="data_analyst_db")
            
            st.session_state.db_config = {
                "type": "mysql",
                "mysql_config": {
                    "host": mysql_host,
                    "port": mysql_port,
                    "user": mysql_user,
                    "password": mysql_password,
                    "database": mysql_database
                }
            }
    
    # Test connection button
    if st.button("🔌 Test Database Connection"):
        with st.spinner("Testing connection..."):
            try:
                from agent import DatabaseConnection
                if st.session_state.db_type == "sqlite":
                    conn = DatabaseConnection.create_connection(
                        "sqlite",
                        db_path=st.session_state.db_config.get("db_path")
                    )
                else:
                    conn = DatabaseConnection.create_connection(
                        "mysql",
                        mysql_config=st.session_state.db_config.get("mysql_config")
                    )
                conn.close()
                st.success("✅ Connection successful!")
            except Exception as e:
                st.error(f"❌ Connection failed: {str(e)}")
    
    st.markdown("---")
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()
    
    # Example Queries
    st.markdown("---")
    st.subheader("💡 Example Queries")
    
    examples = [
        "What columns are in the uploaded CSV?",
        "Calculate average from the first numeric column",
        "Show me the database schema",
        "Compare data from CSV and database",
    ]
    
    for i, example in enumerate(examples):
        if st.button(f"📝 {example[:35]}...", key=f"example_{i}"):
            st.session_state.next_query = example

# Main chat area
st.markdown("### 💬 Chat")

# Display current configuration badge
config_col1, config_col2 = st.columns([1, 3])
with config_col1:
    if st.session_state.uploaded_files:
        st.badge(f"📁 {len(st.session_state.uploaded_files)} CSV file(s)")
with config_col2:
    db_icon = "📦" if st.session_state.db_type == "sqlite" else "🐬"
    st.badge(f"{db_icon} {st.session_state.db_type.upper()}")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display visualizations if any
        if "visualization" in message:
            st.image(message["visualization"])

# Chat input
if prompt := st.chat_input("Ask a question about your data..."):
    # Check if files or database is configured
    if not st.session_state.uploaded_files and not st.session_state.db_config.get("db_path") and not st.session_state.db_config.get("mysql_config"):
        st.warning("⚠️ Please upload a CSV file or configure a database first!")
    else:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Prepare context for the agent
        context_info = f"\n\nCurrent Configuration:\n"
        
        # Add uploaded CSV files to context
        if st.session_state.uploaded_files:
            context_info += f"CSV Files: {[f['path'] for f in st.session_state.uploaded_files]}\n"
        
        # Add database config to context
        if st.session_state.db_type:
            context_info += f"Database Type: {st.session_state.db_type}\n"
            if st.session_state.db_type == "sqlite":
                context_info += f"Database Path: {st.session_state.db_config.get('db_path')}\n"
            else:
                context_info += f"MySQL Database: {st.session_state.db_config.get('mysql_config', {}).get('database')}\n"
        
        # Process query with context
        query_with_context = prompt + context_info
        
        # Process query
        with st.chat_message("assistant"):
            with st.spinner("Analyzing your data..."):
                try:
                    response = process_query(query_with_context, thread_id=session_id)
                    st.markdown(response)
                    
                    # Check for visualizations
                    if os.path.exists(VISUALIZATION_FOLDER):
                        viz_files = [f for f in os.listdir(VISUALIZATION_FOLDER) 
                                    if f.endswith('.png')]
                        if viz_files:
                            # Show the most recent visualization
                            latest_viz = os.path.join(VISUALIZATION_FOLDER, 
                                                     sorted(viz_files)[-1])
                            st.image(latest_viz)
                            
                            # Add to message history
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": response,
                                "visualization": latest_viz
                            })
                        else:
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": response
                            })
                    else:
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response
                        })
                        
                except Exception as e:
                    error_msg = f"Error processing query: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })

# Handle example queries
if "next_query" in st.session_state:
    st.session_state.messages.append({"role": "user", "content": st.session_state.next_query})
    
    with st.chat_message("assistant"):
        with st.spinner("Analyzing your data..."):
            try:
                response = process_query(st.session_state.next_query, thread_id=session_id)
                st.markdown(response)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })
            except Exception as e:
                error_msg = f"Error processing query: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })
    
    del st.session_state.next_query
    st.rerun()

# Footer info
st.sidebar.markdown("---")
st.sidebar.markdown("""
### 📚 About
This agent uses:
- **CSV Agent**: Analyzes uploaded or local CSV files
- **SQL Agent**: Queries SQLite or MySQL databases
- **Supervisor**: Coordinates agents for complex queries
- **LangGraph**: Orchestrates multi-agent workflows

### 🔧 Features
- ✅ Upload multiple CSV files
- ✅ SQLite database support
- ✅ MySQL database support
- ✅ Interactive chat interface
- ✅ Data visualization
- ✅ Conversation memory
""")

# Add some styling
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .stButton>button {
        width: 100%;
    }
    div[data-testid="stBadge"] {
        margin-right: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)
