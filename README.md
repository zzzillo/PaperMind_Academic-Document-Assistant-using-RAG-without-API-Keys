# PaperMind

An intelligent academic document assistant for scholarly research and analysis.

## Application Preview

![PaperMind Application](display.png)
*PaperMind interface showing document upload and chat functionality*

## Description

PaperMind is a RAG (Retrieval-Augmented Generation) application built with LangGraph and LangChain using Streamlit that helps researchers analyze academic papers and documents. Simply upload your papers in PDF format and ask questions about their content using natural language. This means you can use the app without any API keys from external LLM providers and use your own device as the host for local inference.

**Key Features:**
- Upload and analyze multiple PDF documents
- Ask questions about your documents in natural language
- Get accurate, context-aware responses based only on your uploaded content
- No API keys required - runs completely locally
- Free to use with local Llama models

**Technology Stack:**
- **Framework:** Streamlit
- **RAG Implementation:** LangChain + LangGraph
- **LLM Model:** Llama 3.1:8b (via Ollama)
- **Vector Database:** FAISS
- **Document Processing:** PyPDF2

## Prerequisites

Before running PaperMind, you need to install Ollama and download the Llama model.

### Install Ollama

1. Go to [https://ollama.com](https://ollama.com)
2. Download and install Ollama for your operating system
3. Open terminal and run:
   ```bash
   ollama run llama3.1:8b #If you want to use a different model, look for model here https://ollama.com/library
   ```

### Change Model (Optional)

If you want to use a different model, change this line in the code:
```python
model = "Your Model"  # Replace "llama3.1:8b" with your preferred model
```

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd papermind
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   streamlit run app.py
   ```

## How to Use

1. **Start the application** - Run `streamlit run app.py`
2. **Upload PDFs** - Use the sidebar to upload your academic papers or documents
3. **Process Documents** - Click "Process Documents" to create the vector index
4. **Ask Questions** - Start asking questions about your documents in the chat interface
5. **Get Answers** - PaperMind will search your documents and provide relevant answers

## Features

- **Document Upload:** Support for multiple PDF files
- **Intelligent Search:** Uses vector similarity search to find relevant content
- **Contextual Answers:** Responses based strictly on uploaded document content
- **Academic Focus:** Designed specifically for scholarly research and analysis
- **Local Processing:** No data leaves your machine - complete privacy
- **Free to Use:** No API costs or subscription fees

## Requirements

See `requirements.txt` for full dependency list.
