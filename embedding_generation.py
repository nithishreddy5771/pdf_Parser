import asyncio
from typing import List, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from transformers import CLIPProcessor, CLIPModel
import base64
from PIL import Image
import io

class EmbeddingGenerator:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize models
        self.text_model = SentenceTransformer(
            config.get('text_model', 'all-MiniLM-L6-v2')
        )
        # Move text model to device if possible
        if hasattr(self.text_model, 'to'):
            self.text_model.to(self.device)
        
        # Initialize multimodal model for images
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
        # Move models to appropriate device
        self.clip_model.to(self.device)
        
    async def generate_embeddings(self, processed_data: Dict[str, List[Dict]]) -> Dict[str, List[Dict]]:
        """
        Generate embeddings for all content types
        """
        embedded_data = {
            'text_embeddings': [],
            'image_embeddings': [],
            'table_embeddings': []
        }
        
        # Generate text embeddings
        if processed_data['text_chunks']:
            text_embeddings = await self._generate_text_embeddings(
                processed_data['text_chunks']
            )
            embedded_data['text_embeddings'] = text_embeddings
        
        # Generate image embeddings
        if processed_data['image_data']:
            image_embeddings = await self._generate_image_embeddings(
                processed_data['image_data']
            )
            embedded_data['image_embeddings'] = image_embeddings
        
        # Generate table embeddings
        if processed_data['table_data']:
            table_embeddings = await self._generate_table_embeddings(
                processed_data['table_data']
            )
            embedded_data['table_embeddings'] = table_embeddings
        
        return embedded_data
    
    async def _generate_text_embeddings(self, text_chunks: List[Dict]) -> List[Dict]:
        """
        Generate embeddings for text chunks
        """
        texts = [chunk['content'] for chunk in text_chunks]
        
        # Generate embeddings in batches for efficiency
        batch_size = self.config.get('batch_size', 32)
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.text_model.encode(
                batch_texts, 
                convert_to_tensor=True,
                device=str(self.device) if 'device' in self.text_model.encode.__code__.co_varnames else None
            )
            if isinstance(batch_embeddings, torch.Tensor):
                batch_embeddings = batch_embeddings.cpu().numpy()
            embeddings.extend(batch_embeddings)
        
        # Combine embeddings with metadata
        embedded_chunks = []
        for chunk, embedding in zip(text_chunks, embeddings):
            chunk_copy = chunk.copy()
            chunk_copy['embedding'] = embedding.tolist() if hasattr(embedding, 'tolist') else embedding
            chunk_copy['embedding_model'] = self.text_model.__class__.__name__
            embedded_chunks.append(chunk_copy)
        
        return embedded_chunks
    
    async def _generate_image_embeddings(self, image_data: List[Dict]) -> List[Dict]:
        """
        Generate embeddings for images using CLIP
        """
        embedded_images = []
        
        for image_item in image_data:
            try:
                # Process image
                if image_item.get('image_path'):
                    image = Image.open(image_item['image_path'])
                    
                    # Generate visual embedding
                    inputs = self.clip_processor(images=image, return_tensors="pt")
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    
                    with torch.no_grad():
                        image_features = self.clip_model.get_image_features(**inputs)
                        image_embedding = image_features.cpu().numpy().flatten()
                    
                    # Generate text embedding from OCR content
                    ocr_text = image_item.get('ocr_text', '')
                    text_embedding = None
                    if ocr_text:
                        text_embedding = self.text_model.encode([ocr_text], device=str(self.device) if 'device' in self.text_model.encode.__code__.co_varnames else None)[0]
                    
                    image_copy = image_item.copy()
                    image_copy['visual_embedding'] = image_embedding.tolist()
                    image_copy['text_embedding'] = text_embedding.tolist() if text_embedding is not None and hasattr(text_embedding, 'tolist') else text_embedding
                    image_copy['embedding_model'] = 'clip-vit-base-patch32'
                    
                    embedded_images.append(image_copy)
                    
            except Exception as e:
                print(f"Error processing image {image_item.get('element_id')}: {e}")
                continue
        
        return embedded_images
    
    async def _generate_table_embeddings(self, table_data: List[Dict]) -> List[Dict]:
        """
        Generate embeddings for table content
        """
        table_texts = [table['table_text'] for table in table_data]
        
        if not table_texts:
            return []
        
        # Generate embeddings for table text representations
        embeddings = self.text_model.encode(table_texts, convert_to_tensor=True, device=str(self.device) if 'device' in self.text_model.encode.__code__.co_varnames else None)
        
        embedded_tables = []
        for table, embedding in zip(table_data, embeddings):
            table_copy = table.copy()
            table_copy['embedding'] = embedding.cpu().numpy().tolist() if isinstance(embedding, torch.Tensor) else embedding.tolist() if hasattr(embedding, 'tolist') else embedding
            table_copy['embedding_model'] = self.text_model.__class__.__name__
            embedded_tables.append(table_copy)
        
        return embedded_tables
