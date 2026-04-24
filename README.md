# RAG-Based Resume Matching System

A Retrieval-Augmented Generation system that matches job descriptions to candidate resumes using semantic search and hybrid ranking.

## Project Structure

```
├── resumes/                    # 35 resume PDF files
├── job_descriptions/           # 6 job description text files
├── resume_rag.py               # Part A: Document processing pipeline
├── job_matcher.py              # Part B: Job matching engine
├── generate_resumes.py         # Script to generate synthetic resumes
├── experimentation.ipynb       # Jupyter notebook for analysis
├── requirements.txt            # Python dependencies
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Build the Vector Database
```python
from resume_rag import ResumeRAG

rag = ResumeRAG()
rag.process_resumes("resumes/")
```

### 2. Match Resumes to Job Descriptions
```python
from job_matcher import JobMatcher

matcher = JobMatcher()
results = matcher.match("job_descriptions/senior_ml_engineer.txt")
print(results)
```

## Components

### resume_rag.py
- Loads PDF resumes using pdfplumber
- Chunks documents by section (Education, Experience, Skills, Summary)
- Generates embeddings using sentence-transformers (all-MiniLM-L6-v2)
- Stores embeddings and metadata in ChromaDB

### job_matcher.py
- Accepts job descriptions as input
- Performs semantic search against the vector database
- Implements hybrid search combining semantic similarity with keyword matching
- Scores candidates on a 0-100 scale
- Returns structured JSON output with match reasoning

## Tech Stack
- Python 3.10+
- ChromaDB (vector database)
- sentence-transformers (embeddings)
- pdfplumber (PDF parsing)
