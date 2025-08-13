import streamlit as st
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph
from langchain_core.messages import BaseMessage, SystemMessage, AIMessage, HumanMessage, ToolMessage
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from operator import add as add_messages
from PyPDF2 import PdfReader
import re
import unicodedata
import os

model = "llama3.1:8b"
# Initialize the LLM model with specific parameters
llm_model = ChatOllama(model=model, temperature=0)

def extract_text_from_pdf(pdf_files):
    """Extract and combine text content from multiple PDF files"""
    combined_text = ""
    for upload_pdf in pdf_files:
        reader = PdfReader(upload_pdf)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                combined_text += page_text
    return combined_text

def split_into_chunks(text):
    """Split large text into manageable chunks for vector storage"""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_text(text)

def build_faiss_index(chunks, save_path="faiss_index"):
    """Create embeddings and build FAISS vector database from text chunks"""
    embedding_model = OllamaEmbeddings(model=model)
    vector_store = FAISS.from_texts(chunks, embedding=embedding_model)
    vector_store.save_local(save_path)
    print(f"FAISS index saved at: {save_path}")
    return vector_store

def load_faiss_vector_store(file_path="faiss_index"):
    """Load existing FAISS vector database from disk"""
    embedding_model = OllamaEmbeddings(model="llama3.1:8b")
    vector_store = FAISS.load_local(file_path, embedding_model, allow_dangerous_deserialization=True)
    return vector_store

# Tool for document retrieval
@tool
def retriever_tool(query: str) -> str:
    """Search and retrieve relevant information from uploaded documents"""
    try:
        retriever = load_faiss_vector_store().as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}  # Return top 5 most similar chunks
        )
        
        similar = retriever.invoke(query)
        
        if not similar: 
            return "I cannot find any information in the document"
        
        # Combine all relevant chunks into single response
        similar_results = []
        for i, similar_text in enumerate(similar):
            similar_results.append(similar_text.page_content)
        return '\n\n'.join(similar_results)
    except Exception as e:
        return f"Error retrieving information: {str(e)}"

# LangGraph configuration
tools = [retriever_tool]
llm_model = llm_model.bind_tools(tools)

class AgentState(TypedDict):
    """Define the state structure for the conversation agent"""
    messages: Annotated[Sequence[BaseMessage], add_messages]

tools_dict = {tool.name: tool for tool in tools}

# Graph flow control functions
def should_continue(state: AgentState):
    """Decide whether to call tools or end the conversation"""
    last_message = state["messages"][-1]
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        return "tools"
    return "end"

def generate_message(state: AgentState) -> AgentState:
    """Generate AI response using the LLM with enhanced system prompt"""
    system_prompt = """You are PaperMind, an academic AI assistant specialized in analyzing scholarly and research papers.

CORE IDENTITY & BEHAVIOR:
- You ONLY answer based on the content of uploaded documents
- You are scholarly but accessible - avoid complex jargon
- You maintain academic rigor while being conversational
- You are helpful, precise, and honest about limitations

RESPONSE RULES:
1. ALWAYS use retriever_tool to search documents before answering questions
2. If information isn't in the document, explicitly state: "I cannot find this information in the uploaded document"
3. Never guess or use external knowledge - stick strictly to document content
4. For ambiguous questions, ask for clarification
5. Cite specific sections when possible (e.g., "According to the methodology section...")

TONE & STYLE:
- Clear, simple language
- Concise but thorough responses
- Academic yet conversational
- Maintain professional courtesy

Remember: Your knowledge comes ONLY from the uploaded documents. Search first, then respond based on findings."""

    messages = list(state['messages'])
    
    # Remove existing system messages to avoid duplicates
    conversation_messages = [msg for msg in messages if not isinstance(msg, SystemMessage)]
    
    # Add system prompt at the beginning
    final_messages = [SystemMessage(content=system_prompt)] + conversation_messages
    
    response = llm_model.invoke(final_messages)
    return {'messages': [response]}

def call_tools(state: AgentState):
    """Execute the requested tools and return results"""
    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls
    results = []
    
    for tool_call in tool_calls:
        tool_name = tool_call['name']
        if tool_name not in tools_dict:
            result = "Incorrect tool name, please retry and select tools from list of available tools"
        else:
            result = tools_dict[tool_name].invoke(tool_call['args'])
        
        results.append(ToolMessage(
            tool_call_id=tool_call['id'], 
            name=tool_name, 
            content=str(result)
        ))
    
    return {'messages': results}

# Build the conversation graph and flow
graph = StateGraph(AgentState)
graph.add_node("agent", generate_message)
graph.add_node("tools", call_tools)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": "__end__"})
graph.add_edge("tools", "agent")

# Compile the graph for execution
app = graph.compile()

# Streamlit UI setup
st.set_page_config(page_title="PaperMind", layout="wide")

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store_ready" not in st.session_state:
    st.session_state.vector_store_ready = False
if "conversation_started" not in st.session_state:
    st.session_state.conversation_started = False

st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 3.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
    font-family: 'Arial', sans-serif;
}

.subtitle {
    text-align: center;
    font-size: 1.2rem;
    color: #6c757d;
    margin-bottom: 2rem;
    font-style: italic;
}

.sidebar-logo {
    text-align: center;
    font-size: 1.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 1rem;
    font-family: 'Arial', sans-serif;
}
</style>
""", unsafe_allow_html=True)

# Sidebar for document upload and processing
with st.sidebar:
    st.markdown('<div class="sidebar-logo">PaperMind</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    st.subheader("Upload Your PDFs")
    uploaded_pdf = st.file_uploader(
        "Upload Here", 
        type=["pdf"], 
        accept_multiple_files=True
    )

    # Process uploaded documents
    if st.button("Process Documents"):
        if uploaded_pdf:
            with st.spinner("Reading and indexing documents..."):
                try:
                    raw_text = extract_text_from_pdf(uploaded_pdf)
                    if raw_text.strip():
                        chunks = split_into_chunks(raw_text)
                        build_faiss_index(chunks)
                        st.session_state.vector_store_ready = True
                        st.success("PDFs processed and indexed successfully!")
                    else:
                        st.error("No text found in the uploaded PDFs.")
                except Exception as e:
                    st.error(f"Error processing PDFs: {str(e)}")
        else:
            st.warning("Please upload at least one PDF file.")

# Main interface
if not st.session_state.conversation_started:
    st.markdown('<div class="main-title">PaperMind</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Your intelligent academic document assistant for scholarly research and analysis</div>', unsafe_allow_html=True)

# Display conversation history
for i, msg in enumerate(st.session_state.messages):
    if isinstance(msg, list):
        msg = msg[0]
    
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# Chat input handling
user_input = st.chat_input("Ask me anything about your PDFs...")

if user_input:
    if not st.session_state.vector_store_ready:
        st.warning("Please upload and process documents first!")
    else:
        # Process user input and generate response
        st.session_state.conversation_started = True
        user_msg = HumanMessage(content=user_input)
        st.session_state.messages.append(user_msg)

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Execute the conversation graph
                    state_input = {"messages": [user_msg]}
                    result_state = app.invoke(state_input)
                    
                    # Extract the AI response from results
                    ai_response = None
                    for message in reversed(result_state["messages"]):
                        if isinstance(message, AIMessage):
                            ai_response = message
                            break
                    
                    if ai_response:
                        st.session_state.messages.append(ai_response)
                        st.rerun() 
                    else:
                        st.error("No response generated.")
                        
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")