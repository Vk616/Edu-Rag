
"""
Personal Study RAG Pipeline
===========================

A complete RAG (Retrieval-Augmented Generation) pipeline for personal studying.
Uses free LLM inference providers and open-source models.
Designed to be deployed on Modal.com or run locally.

Author: AI Assistant
Date: 2025-09-10
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Union
from dataclasses import dataclass
import asyncio
import uuid
from datetime import datetime

# Core dependencies
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import tiktoken
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
import requests
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

# Modal imports (optional - only if deploying on Modal)
try:
    import modal
    MODAL_AVAILABLE = True
except ImportError:
    MODAL_AVAILABLE = False
    modal = None

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    """Represents a document chunk with metadata"""
    content: str
    metadata: Dict
    embedding: Optional[np.ndarray] = None
    chunk_id: str = ""

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = str(uuid.uuid4())

@dataclass 
class RAGConfig:
    """Configuration for RAG pipeline"""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    embedding_model: str = "all-MiniLM-L6-v2"  # Free, fast model
    llm_provider: str = "groq"  # Free tier available
    llm_model: str = "llama-3.3-70b-versatile"
    max_retrieved_chunks: int = 5
    vector_db_path: str = "./vector_store"

class DocumentProcessor:
    """Processes documents and creates chunks"""

    def __init__(self, config: RAGConfig):
        self.config = config
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=self._count_tokens,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def _count_tokens(self, text: str) -> int:
        """Count tokens using OpenAI tokenizer"""
        return len(self.tokenizer.encode(text))

    def load_documents(self, file_paths: List[str]) -> List[Dict]:
        """Load documents from file paths"""
        documents = []

        for file_path in file_paths:
            path = Path(file_path)
            try:
                if path.suffix.lower() == '.pdf':
                    loader = PyPDFLoader(str(path))
                    docs = loader.load()
                    content = "\n".join([doc.page_content for doc in docs])
                elif path.suffix.lower() in ['.txt', '.md']:
                    with open(path, 'r', encoding='utf-8') as f:
                        content = f.read()
                else:
                    logger.warning(f"Unsupported file format: {path.suffix}")
                    continue

                metadata = {
                    "source": str(path),
                    "filename": path.name,
                    "file_type": path.suffix,
                    "file_size": path.stat().st_size,
                    "processed_at": datetime.now().isoformat()
                }

                documents.append({"content": content, "metadata": metadata})
                logger.info(f"Loaded document: {path.name}")

            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")

        return documents

    def create_chunks(self, documents: List[Dict]) -> List[DocumentChunk]:
        """Create chunks from documents"""
        all_chunks = []

        for doc in documents:
            content = doc["content"]
            base_metadata = doc["metadata"]

            text_chunks = self.text_splitter.split_text(content)

            for i, chunk_text in enumerate(text_chunks):
                chunk_metadata = {
                    **base_metadata,
                    "chunk_index": i,
                    "chunk_size": self._count_tokens(chunk_text),
                    "total_chunks": len(text_chunks)
                }

                chunk = DocumentChunk(
                    content=chunk_text,
                    metadata=chunk_metadata
                )
                all_chunks.append(chunk)

        logger.info(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
        return all_chunks

class EmbeddingService:
    """Handles text embedding generation"""

    def __init__(self, config: RAGConfig):
        self.config = config
        self.model = SentenceTransformer(config.embedding_model)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Loaded embedding model: {config.embedding_model} (dim: {self.embedding_dim})")

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for single text"""
        return self.model.encode([text], normalize_embeddings=True)[0]

    def embed_chunks(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """Generate embeddings for document chunks"""
        if not chunks:
            logger.info("Generating embeddings for 0 chunks: nothing to do")
            return []

        texts = [chunk.content for chunk in chunks]

        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        return chunks

class VectorStore:
    """FAISS-based vector storage for document embeddings"""

    def __init__(self, config: RAGConfig, embedding_dim: int):
        self.config = config
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatIP(embedding_dim)  # Inner product for cosine similarity
        self.chunks: List[DocumentChunk] = []
        self.store_path = Path(config.vector_db_path)
        self.store_path.mkdir(exist_ok=True)

    def add_chunks(self, chunks: List[DocumentChunk]):
        """Add chunks to vector store"""
        if not chunks:
            logger.info("No chunks to add to vector store; skipping")
            return

        embeddings = np.array([chunk.embedding for chunk in chunks])
        if embeddings.size == 0:
            logger.info("Empty embeddings array; skipping FAISS add")
            return

        self.index.add(embeddings.astype(np.float32))
        self.chunks.extend(chunks)
        logger.info(f"Added {len(chunks)} chunks to vector store")

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict]:
        """Search for similar chunks"""
        if self.index.ntotal == 0:
            return []

        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append({
                    "content": self.chunks[idx].content,
                    "metadata": self.chunks[idx].metadata,
                    "similarity_score": float(score)
                })

        return results

    def save(self):
        """Save vector store to disk"""
        index_path = self.store_path / "faiss_index.bin"
        chunks_path = self.store_path / "chunks.json"

        faiss.write_index(self.index, str(index_path))

        # Serialize chunks (without embeddings to save space)
        chunks_data = []
        for chunk in self.chunks:
            chunk_data = {
                "content": chunk.content,
                "metadata": chunk.metadata,
                "chunk_id": chunk.chunk_id
            }
            chunks_data.append(chunk_data)

        with open(chunks_path, 'w') as f:
            json.dump(chunks_data, f, indent=2)

        logger.info(f"Saved vector store to {self.store_path}")

    def load(self, embedding_service: EmbeddingService):
        """Load vector store from disk"""
        index_path = self.store_path / "faiss_index.bin"
        chunks_path = self.store_path / "chunks.json"

        if not (index_path.exists() and chunks_path.exists()):
            logger.info("No existing vector store found")
            return

        self.index = faiss.read_index(str(index_path))

        with open(chunks_path, 'r') as f:
            chunks_data = json.load(f)

        # Reconstruct chunks (regenerate embeddings)
        logger.info("Regenerating embeddings for loaded chunks...")
        self.chunks = []
        for chunk_data in chunks_data:
            chunk = DocumentChunk(
                content=chunk_data["content"],
                metadata=chunk_data["metadata"],
                chunk_id=chunk_data["chunk_id"]
            )
            chunk.embedding = embedding_service.embed_text(chunk.content)
            self.chunks.append(chunk)

        logger.info(f"Loaded vector store with {len(self.chunks)} chunks")

class LLMService:
    """Interface for different LLM providers"""

    def __init__(self, config: RAGConfig):
        self.config = config
        self.provider = config.llm_provider
        self.model = config.llm_model

        # Setup API keys from environment
        self.setup_provider()

    def setup_provider(self):
        """Setup provider-specific configuration"""
        if self.provider == "groq":
            self.api_key = os.getenv("GROQ_API_KEY")
            self.base_url = "https://api.groq.com/openai/v1"
        elif self.provider == "openrouter":
            self.api_key = os.getenv("OPENROUTER_API_KEY") 
            self.base_url = "https://openrouter.ai/api/v1"
        elif self.provider == "together":
            self.api_key = os.getenv("TOGETHER_API_KEY")
            self.base_url = "https://api.together.xyz/v1"
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

        if not self.api_key:
            raise ValueError(f"API key not found for provider {self.provider}")

    def generate_response(self, query: str, context_chunks: List[Dict]) -> Dict:
        """Generate response using retrieved context"""
        # Build context from retrieved chunks
        context = "\n\n".join([
            f"Source: {chunk['metadata']['filename']}\n{chunk['content']}"
            for chunk in context_chunks
        ])

        # Create prompt
        prompt = f"""You are a helpful study assistant. Use the following context to answer the user's question. If the information is not available in the context, say so clearly.

Context:
{context}

Question: {query}

Answer:"""

        # API call
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        data = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a helpful study assistant that answers questions based on provided context."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.7,
            "max_tokens": 1000
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data,
                timeout=30
            )
            response.raise_for_status()

            result = response.json()
            answer = result["choices"][0]["message"]["content"]

            return {
                "answer": answer,
                "sources": [chunk["metadata"]["filename"] for chunk in context_chunks],
                "model_used": self.model,
                "provider": self.provider
            }

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {
                "answer": f"Error generating response: {str(e)}",
                "sources": [],
                "model_used": self.model,
                "provider": self.provider
            }

class StudyRAGPipeline:
    """Main RAG pipeline for studying"""

    def __init__(self, config: RAGConfig):
        self.config = config
        self.doc_processor = DocumentProcessor(config)
        self.embedding_service = EmbeddingService(config)
        self.vector_store = VectorStore(config, self.embedding_service.embedding_dim)
        self.llm_service = LLMService(config)

        # Try to load existing vector store
        self.vector_store.load(self.embedding_service)

    def add_documents(self, file_paths: List[str]):
        """Add documents to the knowledge base"""
        logger.info(f"Processing {len(file_paths)} documents...")

        # Load and process documents
        documents = self.doc_processor.load_documents(file_paths)
        if not documents:
            logger.warning("No documents were loaded successfully; nothing to add")
            return
        chunks = self.doc_processor.create_chunks(documents)
        if not chunks:
            logger.warning("No chunks were created from documents; nothing to embed/index")
            return

        # Generate embeddings
        chunks_with_embeddings = self.embedding_service.embed_chunks(chunks)
        if not chunks_with_embeddings:
            logger.warning("Embedding generation returned no chunks; skipping indexing")
            return

        # Add to vector store
        self.vector_store.add_chunks(chunks_with_embeddings)

        # Save vector store
        self.vector_store.save()

        logger.info("Documents added successfully")

    def query(self, question: str) -> Dict:
        """Query the RAG system"""
        logger.info(f"Processing query: {question}")

        # Generate query embedding
        query_embedding = self.embedding_service.embed_text(question)

        # Retrieve relevant chunks
        relevant_chunks = self.vector_store.search(
            query_embedding, 
            k=self.config.max_retrieved_chunks
        )

        if not relevant_chunks:
            return {
                "answer": "No relevant information found in the knowledge base.",
                "sources": [],
                "retrieved_chunks": 0
            }

        # Generate response
        response = self.llm_service.generate_response(question, relevant_chunks)
        response["retrieved_chunks"] = len(relevant_chunks)
        response["chunk_details"] = [
            {
                "source": chunk["metadata"]["filename"],
                "similarity": chunk["similarity_score"],
                "content_preview": chunk["content"][:200] + "..."
            }
            for chunk in relevant_chunks
        ]

        return response

# FastAPI Application for web interface
app = FastAPI(title="Study RAG Pipeline", description="Personal study assistant with RAG")

# Global pipeline instance
pipeline = None

@app.on_event("startup")
async def startup():
    """Initialize pipeline on startup"""
    global pipeline
    config = RAGConfig()
    pipeline = StudyRAGPipeline(config)
    logger.info("RAG Pipeline initialized")

@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload documents to knowledge base"""
    if not pipeline:
        raise HTTPException(status_code=500, detail="Pipeline not initialized")

    # Save uploaded files temporarily
    temp_dir = Path("./temp_uploads")
    temp_dir.mkdir(exist_ok=True)

    file_paths = []
    try:
        for file in files:
            file_path = temp_dir / file.filename
            with open(file_path, "wb") as f:
                content = await file.read()
                f.write(content)
            file_paths.append(str(file_path))

        # Process documents
        pipeline.add_documents(file_paths)

        # Cleanup temp files
        for file_path in file_paths:
            Path(file_path).unlink()

        return JSONResponse({
            "message": f"Successfully processed {len(files)} documents",
            "files": [f.filename for f in files]
        })

    except Exception as e:
        logger.error(f"Error processing upload: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_documents(request: Dict):
    """Query the knowledge base"""
    if not pipeline:
        raise HTTPException(status_code=500, detail="Pipeline not initialized")

    question = request.get("question")
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")

    try:
        response = pipeline.query(question)
        return JSONResponse(response)
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "pipeline_initialized": pipeline is not None}

# Modal deployment setup (if Modal is available)
if MODAL_AVAILABLE:
    # Define Modal image with all dependencies
    image = modal.Image.debian_slim().pip_install([
        "fastapi",
        "uvicorn",
        "sentence-transformers", 
        "faiss-cpu",
        "langchain",
        "langchain-community",
        "tiktoken",
        "numpy",
        "requests",
        "python-multipart",
        "pypdf"
    ])

    # Create Modal app
    modal_app = modal.App("study-rag-pipeline", image=image)

    @modal_app.function(
        gpu="T4",  # Use T4 GPU for embedding generation
        memory=8192,  # 8GB memory
        timeout=3600,  # 1 hour timeout
        allow_concurrent_inputs=10
    )
    @modal.web_endpoint(method="POST", label="study-rag")
    def modal_endpoint(request: Dict):
        """Modal endpoint for RAG queries"""
        return query_documents(request)

# CLI interface for local usage
def main():
    """Main CLI interface"""
    import argparse

    parser = argparse.ArgumentParser(description="Study RAG Pipeline")
    parser.add_argument("--mode", choices=["server", "add", "query"], required=True)
    parser.add_argument("--files", nargs="+", help="Files to add to knowledge base")
    parser.add_argument("--question", help="Question to ask")
    parser.add_argument("--port", type=int, default=8000, help="Server port")

    args = parser.parse_args()

    if args.mode == "server":
        logger.info(f"Starting RAG server on port {args.port}")
        uvicorn.run(app, host="0.0.0.0", port=args.port)

    elif args.mode == "add":
        if not args.files:
            print("Error: --files required for add mode")
            return

        config = RAGConfig()
        pipeline = StudyRAGPipeline(config)
        pipeline.add_documents(args.files)
        print(f"Added {len(args.files)} documents to knowledge base")

    elif args.mode == "query":
        if not args.question:
            print("Error: --question required for query mode")
            return

        config = RAGConfig()
        pipeline = StudyRAGPipeline(config)
        response = pipeline.query(args.question)

        print("\n" + "="*50)
        print("ANSWER:")
        print("="*50)
        print(response["answer"])
        print("\n" + "="*50)
        print("SOURCES:")
        print("="*50)
        for source in response["sources"]:
            print(f"- {source}")

if __name__ == "__main__":
    main()
