# Study RAG Pipeline Setup Guide

## Overview

This RAG (Retrieval-Augmented Generation) pipeline is designed for personal studying. It allows you to:

1. Upload your study materials (PDFs, text files)
2. Ask questions about the content
3. Get answers with source citations
4. Use free LLM providers to minimize costs

## Quick Start

### 1. Local Setup

```bash
# Clone or download the files
git clone <your-repo-url>
cd study-rag-pipeline

# Install dependencies
pip install -r requirements.txt

# Set up API keys (choose one provider)
# Windows PowerShell
$env:GROQ_API_KEY = "your-groq-api-key"
# OR
$env:OPENROUTER_API_KEY = "your-openrouter-key"
# OR  
$env:TOGETHER_API_KEY = "your-together-key"

# macOS/Linux (bash/zsh)
# export GROQ_API_KEY="your-groq-api-key"
# export OPENROUTER_API_KEY="your-openrouter-key"
# export TOGETHER_API_KEY="your-together-key"

# Add documents to knowledge base
python rag_pipeline.py --mode add --files "path/to/study1.pdf" "path/to/notes.txt"

# Query the knowledge base
python rag_pipeline.py --mode query --question "What are the key concepts in machine learning?"

# Start web server
python rag_pipeline.py --mode server --port 8000
```

### 2. Modal Deployment

```bash
# Install Modal CLI
pip install modal

# Login to Modal (cross-platform, avoids PATH issues)
python -m modal token new

# Deploy the RAG pipeline
python -m modal deploy rag_pipeline.py

# The web endpoint will be available at: https://your-username--study-rag-pipeline-study-rag.modal.run
```

## Free LLM Providers

### Groq (Recommended)
- **Speed**: Ultra-fast inference (300+ tokens/sec)
- **Free Tier**: 14,400 requests/day, 6,000 tokens/minute
- **Models**: Llama 3.3 70B, Llama 3.1 8B, Gemma 2 9B
- **Setup**: Get free API key at https://console.groq.com

### OpenRouter  
- **Free Tier**: 20 requests/minute, 50 requests/day
- **Models**: DeepSeek R1, Llama 3.1 8B, Qwen 2.5 7B (all free)
- **Setup**: Get API key at https://openrouter.ai

### Together AI
- **Free Tier**: $1 credit on signup 
- **Models**: Llama 3.3 70B, Llama 3.2 11B Vision
- **Setup**: Get API key at https://api.together.xyz

### Cerebras (Fastest)
- **Speed**: Up to 1,800 tokens/second
- **Free Tier**: 1M tokens/day
- **Models**: Llama 3.3 70B, Llama 3.1 8B
- **Setup**: Get API key at https://cloud.cerebras.ai

## Usage Examples

### Adding Study Materials

```python
from rag_pipeline import StudyRAGPipeline, RAGConfig

config = RAGConfig()
pipeline = StudyRAGPipeline(config)

# Add textbooks, lecture notes, papers
file_paths = [
    "textbook_chapter1.pdf",
    "lecture_notes.md", 
    "research_paper.pdf"
]
pipeline.add_documents(file_paths)
```

### Asking Questions

```python
# Ask specific questions
response = pipeline.query("What is the difference between supervised and unsupervised learning?")

print(response["answer"])
print("Sources:", response["sources"])
```

### Web Interface

After starting the server, visit http://localhost:8000/docs for the interactive API:

- **POST /upload**: Upload study materials
- **POST /query**: Ask questions 
- **GET /health**: Check system status

## Configuration

Edit the `RAGConfig` class to customize:

```python
@dataclass
class RAGConfig:
    chunk_size: int = 1000          # Size of text chunks
    chunk_overlap: int = 200        # Overlap between chunks
    embedding_model: str = "all-MiniLM-L6-v2"  # Embedding model
    llm_provider: str = "groq"      # LLM provider
    llm_model: str = "llama-3.3-70b-versatile"  # LLM model
    max_retrieved_chunks: int = 5   # Chunks to retrieve per query
```

## Performance Optimization

### For Speed
- Use Groq or Cerebras providers
- Use smaller embedding models (all-MiniLM-L6-v2)
- Reduce chunk size and max_retrieved_chunks

### For Accuracy  
- Use larger embedding models (all-mpnet-base-v2)
- Increase max_retrieved_chunks 
- Use more capable LLMs (70B models)

### For Cost Efficiency
- Use free tier providers with generous limits
- Implement caching for repeated queries
- Use smaller, efficient models

## Best Practices

### Document Preparation
1. **Clean PDFs**: Ensure text is extractable, not scanned images
2. **Structure**: Use clear headings and sections
3. **Quality**: Remove duplicates and irrelevant content

### Query Optimization
1. **Be Specific**: Ask focused questions rather than broad ones
2. **Use Keywords**: Include key terms from your study materials  
3. **Iterate**: Refine questions based on initial results

### System Maintenance
1. **Regular Updates**: Re-index when adding new materials
2. **Monitor Usage**: Track API usage to stay within free limits
3. **Backup**: Save vector stores and configurations

## Troubleshooting

### Common Issues

**Error: API key not found**
```powershell
# Windows PowerShell: Make sure environment variable is set (current session)
echo $env:GROQ_API_KEY
$env:GROQ_API_KEY = "your-actual-key"

# Persist for future sessions (user environment)
[System.Environment]::SetEnvironmentVariable("GROQ_API_KEY", "your-actual-key", "User")
```

```bash
# macOS/Linux: check and set
echo $GROQ_API_KEY
export GROQ_API_KEY="your-actual-key"
```

**Error: No module named 'modal'**
```bash
# Modal is optional for local usage
pip install modal
# OR comment out Modal-related code
```

**Error: 'modal' is not recognized (Windows)**
- Most often a PATH issue for Python user scripts. Two easy fixes:
  1) Use the module form (recommended):
      - PowerShell: `python -m modal token new` and `python -m modal deploy rag_pipeline.py`
  2) Add the Python user Scripts folder to PATH for this session (adjust Python313 to your version):
      ```powershell
      $env:Path += ";$env:APPDATA\Python\Python313\Scripts"
      ```
      Then you can run `modal token new` normally.

**Poor retrieval quality**
- Check document processing (are PDFs readable?)
- Try different embedding models
- Adjust chunk size and overlap
- Increase max_retrieved_chunks

**Slow performance**
- Use faster providers (Groq, Cerebras)
- Use smaller embedding models
- Reduce chunk size
- Cache frequent queries

## Advanced Features

### Multi-language Support
```python
config = RAGConfig()
config.embedding_model = "paraphrase-multilingual-MiniLM-L12-v2"
```

### Custom Chunking Strategies
```python
# For code/technical documents
config.chunk_size = 500
config.chunk_overlap = 100

# For narrative text
config.chunk_size = 1500  
config.chunk_overlap = 300
```

### Hybrid Retrieval
```python
# Combine semantic and keyword search
# (Implementation would require additional dependencies like BM25)
```

## Resources

- **Embedding Models**: https://huggingface.co/sentence-transformers
- **Free LLM APIs**: https://github.com/cheahjs/free-llm-api-resources
- **Modal Documentation**: https://modal.com/docs
- **RAG Best Practices**: https://docs.llamaindex.ai/en/stable/

## Contributing

This is a template pipeline. Customize it for your specific study needs:

1. Add support for more document formats
2. Implement conversation memory
3. Add evaluation metrics
4. Create subject-specific configurations
5. Build a better web UI

Happy studying! 📚🤖
