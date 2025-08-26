import asyncio
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, OptimizersConfig
import uuid

class VectorStore:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.client = QdrantClient(
            host=config.get('qdrant_host', 'localhost'),
            port=config.get('qdrant_port', 6333),
            api_key=config.get('qdrant_api_key')
        )
        self.collections = {
            'text': config.get('text_collection', 'pdf_text'),
            'images': config.get('image_collection', 'pdf_images'),
            'tables': config.get('table_collection', 'pdf_tables')
        }
        
    async def initialize_collections(self):
        """
        Initialize vector collections for different content types
        """
        # Text collection
        await self._create_collection(
            self.collections['text'],
            vector_size=384,  # all-MiniLM-L6-v2 dimension
            distance=Distance.COSINE
        )
        
        # Image collection with multiple vectors
        await self._create_collection(
            self.collections['images'],
            vector_configs={
                'visual': VectorParams(size=512, distance=Distance.COSINE),  # CLIP visual
                'text': VectorParams(size=384, distance=Distance.COSINE)     # OCR text
            }
        )
        
        # Table collection
        await self._create_collection(
            self.collections['tables'],
            vector_size=384,
            distance=Distance.COSINE
        )
    
    async def _create_collection(self, collection_name: str, 
                               vector_size: Optional[int] = None,
                               vector_configs: Optional[Dict] = None,
                               distance: Distance = Distance.COSINE):
        """
        Create a collection if it doesn't exist
        """
        try:
            collections = self.client.get_collections()
            existing_names = [col.name for col in collections.collections]
            
            if collection_name not in existing_names:
                if vector_configs:
                    self.client.create_collection(
                        collection_name=collection_name,
                        vectors_config=vector_configs,
                        optimizers_config=OptimizersConfig(
                            deleted_threshold=0.2,
                            vacuum_min_vector_number=1000,
                            default_segment_number=0,
                        )
                    )
                else:
                    self.client.create_collection(
                        collection_name=collection_name,
                        vectors_config=VectorParams(size=vector_size, distance=distance),
                        optimizers_config=OptimizersConfig(
                            deleted_threshold=0.2,
                            vacuum_min_vector_number=1000,
                            default_segment_number=0,
                        )
                    )
                print(f"Created collection: {collection_name}")
            else:
                print(f"Collection {collection_name} already exists")
        except Exception as e:
            print(f"Error creating collection {collection_name}: {e}")
            raise
    
    async def store_embeddings(self, embedded_data: Dict[str, List[Dict]]):
        """
        Store all embeddings in appropriate collections
        """
        tasks = []
        
        if embedded_data.get('text_embeddings'):
            tasks.append(self._store_text_embeddings(embedded_data['text_embeddings']))
        
        if embedded_data.get('image_embeddings'):
            tasks.append(self._store_image_embeddings(embedded_data['image_embeddings']))
        
        if embedded_data.get('table_embeddings'):
            tasks.append(self._store_table_embeddings(embedded_data['table_embeddings']))
        
        await asyncio.gather(*tasks)
    
    async def _store_text_embeddings(self, text_embeddings: List[Dict]):
        """
        Store text embeddings in the text collection
        """
        points = []
        for item in text_embeddings:
            point_id = str(uuid.uuid4())
            payload = {k: v for k, v in item.items() if k != 'embedding'}
            
            points.append(models.PointStruct(
                id=point_id,
                vector=item['embedding'],
                payload=payload
            ))
        
        if points:
            self.client.upsert(
                collection_name=self.collections['text'],
                points=points
            )
            print(f"Stored {len(points)} text embeddings")
    
    async def _store_image_embeddings(self, image_embeddings: List[Dict]):
        """
        Store image embeddings with both visual and text vectors
        """
        points = []
        for item in image_embeddings:
            point_id = str(uuid.uuid4())
            payload = {k: v for k, v in item.items() 
                      if k not in ['visual_embedding', 'text_embedding']}
            
            vectors = {}
            if item.get('visual_embedding'):
                vectors['visual'] = item['visual_embedding']
            if item.get('text_embedding'):
                vectors['text'] = item['text_embedding']
            
            if vectors:
                points.append(models.PointStruct(
                    id=point_id,
                    vector=vectors,
                    payload=payload
                ))
        
        if points:
            self.client.upsert(
                collection_name=self.collections['images'],
                points=points
            )
            print(f"Stored {len(points)} image embeddings")
    
    async def _store_table_embeddings(self, table_embeddings: List[Dict]):
        """
        Store table embeddings in the table collection
        """
        points = []
        for item in table_embeddings:
            point_id = str(uuid.uuid4())
            payload = {k: v for k, v in item.items() if k != 'embedding'}
            
            points.append(models.PointStruct(
                id=point_id,
                vector=item['embedding'],
                payload=payload
            ))
        
        if points:
            self.client.upsert(
                collection_name=self.collections['tables'],
                points=points
            )
            print(f"Stored {len(points)} table embeddings")
