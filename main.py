from fastapi import FastAPI, HTTPException, Depends, Security, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union
import asyncio
import jwt
from datetime import datetime, timedelta
import logging
import os
from dotenv import load_dotenv
from vector_storage import VectorStore
from embedding_generation import EmbeddingGenerator
from qdrant_client.http import models

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="PDF Search API",
    description="Advanced search API for PDF-extracted content",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure based on your requirements
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="Search query")
    content_types: Optional[List[str]] = Field(
        default=["text", "images", "tables"], 
        description="Content types to search"
    )
    document_ids: Optional[List[str]] = Field(
        default=None, 
        description="Specific document IDs to search within"
    )
    page_numbers: Optional[List[int]] = Field(
        default=None, 
        description="Specific page numbers to search within"
    )
    limit: int = Field(default=10, ge=1, le=100, description="Maximum results to return")
    min_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Minimum similarity score")
    hybrid_search: bool = Field(default=True, description="Enable hybrid search (semantic + keyword)")

class SearchResult(BaseModel):
    element_id: str
    document_id: str
    content_type: str
    content: str
    page_number: int
    score: float
    metadata: Dict[str, Any]
    highlights: Optional[List[str]] = None

class SearchResponse(BaseModel):
    query: str
    total_results: int
    execution_time_ms: float
    results: List[SearchResult]
    aggregations: Optional[Dict[str, Any]] = None

class SearchEngine:
    def __init__(self, vector_store: VectorStore, embedding_generator: EmbeddingGenerator):
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        
    async def search(self, request: SearchRequest) -> SearchResponse:
        """
        Execute comprehensive search across all content types
        """
        start_time = datetime.utcnow()
        
        # Generate query embedding
        query_embedding = self.embedding_generator.text_model.encode([request.query])[0]
        
        # Execute searches across different content types
        search_tasks = []
        
        if "text" in request.content_types:
            search_tasks.append(self._search_text(query_embedding, request))
        
        if "images" in request.content_types:
            search_tasks.append(self._search_images(query_embedding, request))
        
        if "tables" in request.content_types:
            search_tasks.append(self._search_tables(query_embedding, request))
        
        # Execute all searches concurrently
        search_results = await asyncio.gather(*search_tasks, return_exceptions=True)
        
        # Combine and rank results
        all_results = []
        for results in search_results:
            if not isinstance(results, Exception):
                all_results.extend(results)
        
        # Apply hybrid search if enabled
        if request.hybrid_search:
            all_results = await self._apply_hybrid_ranking(all_results, request.query)
        
        # Sort by score and apply limit
        all_results.sort(key=lambda x: x.score, reverse=True)
        filtered_results = [r for r in all_results if r.score >= request.min_score]
        limited_results = filtered_results[:request.limit]
        
        # Calculate execution time
        execution_time = (datetime.utcnow() - start_time).total_seconds() * 1000
        
        return SearchResponse(
            query=request.query,
            total_results=len(filtered_results),
            execution_time_ms=execution_time,
            results=limited_results,
            aggregations=self._generate_aggregations(filtered_results)
        )
    
    async def _search_text(self, query_embedding: List[float], 
                          request: SearchRequest) -> List[SearchResult]:
        """
        Search text content
        """
        filters = self._build_filters(request)
        
        search_result = self.vector_store.client.search(
            collection_name=self.vector_store.collections['text'],
            query_vector=query_embedding,
            limit=request.limit * 2,  # Get more results for better ranking
            query_filter=filters,
            with_payload=True,
            with_vectors=False
        )
        
        results = []
        for point in search_result:
            result = SearchResult(
                element_id=point.payload['element_id'],
                document_id=point.payload['document_id'],
                content_type='text',
                content=point.payload['content'],
                page_number=point.payload.get('page_number', 0),
                score=point.score,
                metadata={
                    'word_count': point.payload.get('word_count', 0),
                    'chunk_index': point.payload.get('chunk_index', 0),
                    'position': point.payload.get('position', {})
                }
            )
            results.append(result)
        
        return results
    
    async def _search_images(self, query_embedding: List[float], 
                           request: SearchRequest) -> List[SearchResult]:
        """
        Search image content using both visual and text embeddings
        """
        filters = self._build_filters(request)
        results = []
        
        # Search using text embedding (OCR content)
        try:
            text_search = self.vector_store.client.search(
                collection_name=self.vector_store.collections['images'],
                query_vector=('text', query_embedding),
                limit=request.limit,
                query_filter=filters,
                with_payload=True,
                with_vectors=False
            )
            
            for point in text_search:
                result = SearchResult(
                    element_id=point.payload['element_id'],
                    document_id=point.payload['document_id'],
                    content_type='image',
                    content=point.payload.get('ocr_text', ''),
                    page_number=point.payload.get('page_number', 0),
                    score=point.score,
                    metadata={
                        'image_path': point.payload.get('image_path'),
                        'alt_text': point.payload.get('alt_text', ''),
                        'dimensions': point.payload.get('dimensions', {}),
                        'search_type': 'text_content'
                    }
                )
                results.append(result)
        except Exception as e:
            logger.error(f"Error in image text search: {e}")
        
        return results
    
    async def _search_tables(self, query_embedding: List[float], 
                           request: SearchRequest) -> List[SearchResult]:
        """
        Search table content
        """
        filters = self._build_filters(request)
        
        search_result = self.vector_store.client.search(
            collection_name=self.vector_store.collections['tables'],
            query_vector=query_embedding,
            limit=request.limit,
            query_filter=filters,
            with_payload=True,
            with_vectors=False
        )
        
        results = []
        for point in search_result:
            result = SearchResult(
                element_id=point.payload['element_id'],
                document_id=point.payload['document_id'],
                content_type='table',
                content=point.payload['table_text'],
                page_number=point.payload.get('page_number', 0),
                score=point.score,
                metadata={
                    'headers': point.payload.get('headers', []),
                    'row_count': point.payload.get('row_count', 0),
                    'column_count': point.payload.get('column_count', 0),
                    'table_json': point.payload.get('table_json', '{}')
                }
            )
            results.append(result)
        
        return results
    
    def _build_filters(self, request: SearchRequest) -> Optional[models.Filter]:
        """
        Build query filters based on request parameters
        """
        conditions = []
        
        if request.document_ids:
            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(any=request.document_ids)
                )
            )
        
        if request.page_numbers:
            conditions.append(
                models.FieldCondition(
                    key="page_number",
                    match=models.MatchAny(any=request.page_numbers)
                )
            )
        
        if conditions:
            return models.Filter(must=conditions)
        
        return None
    
    async def _apply_hybrid_ranking(self, results: List[SearchResult], 
                                  query: str) -> List[SearchResult]:
        """
        Apply hybrid ranking combining semantic and keyword matching
        """
        query_words = set(query.lower().split())
        
        for result in results:
            content_words = set(result.content.lower().split())
            keyword_overlap = len(query_words.intersection(content_words)) / len(query_words)
            
            # Combine semantic score with keyword overlap
            result.score = 0.7 * result.score + 0.3 * keyword_overlap
        
        return results
    
    def _generate_aggregations(self, results: List[SearchResult]) -> Dict[str, Any]:
        """
        Generate aggregations for search results
        """
        content_type_counts = {}
        document_counts = {}
        page_counts = {}
        
        for result in results:
            content_type_counts[result.content_type] = content_type_counts.get(result.content_type, 0) + 1
            document_counts[result.document_id] = document_counts.get(result.document_id, 0) + 1
            page_counts[result.page_number] = page_counts.get(result.page_number, 0) + 1
        
        return {
            'content_types': content_type_counts,
            'documents': document_counts,
            'pages': page_counts
        }

# Initialize components
config = {
    'qdrant_host': 'localhost',
    'qdrant_port': 6333,
    'text_model': 'all-MiniLM-L6-v2',
    'batch_size': 32
}

vector_store = VectorStore(config)
embedding_generator = EmbeddingGenerator(config)
search_engine = SearchEngine(vector_store, embedding_generator)


# Authentication dependency
async def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    """
    Verify JWT token for API authentication
    """
    try:
        token = credentials.credentials
        load_dotenv()
        secret_key = os.getenv("SECRET_KEY")
        if not isinstance(secret_key, str):
            secret_key = str(secret_key)
        payload = jwt.decode(token, secret_key, algorithms=["HS256"])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired"
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )

# Login endpoint for obtaining JWT Bearer token
from fastapi import Form

class LoginRequest(BaseModel):
    username: str
    password: str

@app.post("/login")
async def login(login_req: LoginRequest):
    """
    Login endpoint to get JWT Bearer token
    """
    load_dotenv()
    secret_key = os.getenv("SECRET_KEY", "mysecret")
    # Dummy authentication for demonstration; replace with real user validation
    if login_req.username == "admin" and login_req.password == "password":
        payload = {
            "sub": login_req.username,
            "exp": datetime.utcnow() + timedelta(hours=1)
        }
        token = jwt.encode(payload, secret_key, algorithm="HS256")
        return {"access_token": token, "token_type": "Bearer"}
    else:
        raise HTTPException(status_code=401, detail="Invalid username or password")

@app.post("/search", response_model=SearchResponse)
async def search_content(
    request: SearchRequest,
    user: dict = Depends(verify_token)
):
    """
    Search across PDF-extracted content
    """
    try:
        results = await search_engine.search(request)
        return results
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal search error"
        )

@app.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
