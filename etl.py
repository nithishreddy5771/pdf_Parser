import asyncio
import json
import hashlib
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import aiofiles
from pydantic import BaseModel, validator

@dataclass
class PDFContent:
    document_id: str
    file_name: str
    extraction_timestamp: datetime
    paragraphs: List[Dict[str, Any]]
    images: List[Dict[str, Any]]
    tables: List[Dict[str, Any]]
    metadata: Dict[str, Any]

class ContentProcessor:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.supported_languages = config.get('languages', ['en'])
        self.max_chunk_size = config.get('max_chunk_size', 1000)
        
    async def process_pdf_content(self, content: PDFContent) -> Dict[str, List[Dict]]:
        """
        Process extracted PDF content and prepare for embedding generation
        """
        processed_data = {
            'text_chunks': [],
            'image_data': [],
            'table_data': []
        }
        
        # Process paragraphs with chunking and metadata preservation
        for idx, paragraph in enumerate(content.paragraphs):
            chunks = await self._chunk_text(
                paragraph['text'], 
                paragraph.get('page_number', 0),
                paragraph.get('position', {}),
                content.document_id,
                f"para_{idx}"
            )
            processed_data['text_chunks'].extend(chunks)
        
        # Process images with OCR text and visual features
        for idx, image in enumerate(content.images):
            image_item = await self._process_image(
                image, 
                content.document_id, 
                f"img_{idx}"
            )
            processed_data['image_data'].append(image_item)
        
        # Process tables with structure preservation
        for idx, table in enumerate(content.tables):
            table_item = await self._process_table(
                table, 
                content.document_id, 
                f"table_{idx}"
            )
            processed_data['table_data'].append(table_item)
        
        return processed_data
    
    async def _chunk_text(self, text: str, page_num: int, position: Dict, 
                         doc_id: str, element_id: str) -> List[Dict]:
        """
        Intelligent text chunking with overlap and context preservation
        """
        chunks = []
        words = text.split()
        
        for i in range(0, len(words), self.max_chunk_size - 100):  # 100 word overlap
            chunk_words = words[i:i + self.max_chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            chunk_id = hashlib.md5(
                f"{doc_id}_{element_id}_{i}".encode()
            ).hexdigest()
            
            chunks.append({
                'chunk_id': chunk_id,
                'document_id': doc_id,
                'element_id': element_id,
                'content': chunk_text,
                'content_type': 'text',
                'page_number': page_num,
                'position': position,
                'chunk_index': i // (self.max_chunk_size - 100),
                'word_count': len(chunk_words),
                'created_at': datetime.utcnow().isoformat()
            })
        
        return chunks
    
    async def _process_image(self, image_data: Dict, doc_id: str, 
                           element_id: str) -> Dict:
        """
        Process image data including OCR and visual feature extraction
        """
        return {
            'element_id': f"{doc_id}_{element_id}",
            'document_id': doc_id,
            'content_type': 'image',
            'image_path': image_data.get('path'),
            'ocr_text': image_data.get('ocr_text', ''),
            'alt_text': image_data.get('alt_text', ''),
            'page_number': image_data.get('page_number', 0),
            'position': image_data.get('position', {}),
            'dimensions': image_data.get('dimensions', {}),
            'file_format': image_data.get('format', 'unknown'),
            'created_at': datetime.utcnow().isoformat()
        }
    
    async def _process_table(self, table_data: Dict, doc_id: str, 
                           element_id: str) -> Dict:
        """
        Process table data with structure and content preservation
        """
        # Convert table to searchable text formats
        table_text = self._table_to_text(table_data.get('data', []))
        table_json = json.dumps(table_data.get('data', []))
        
        return {
            'element_id': f"{doc_id}_{element_id}",
            'document_id': doc_id,
            'content_type': 'table',
            'table_text': table_text,
            'table_json': table_json,
            'headers': table_data.get('headers', []),
            'row_count': table_data.get('row_count', 0),
            'column_count': table_data.get('column_count', 0),
            'page_number': table_data.get('page_number', 0),
            'position': table_data.get('position', {}),
            'created_at': datetime.utcnow().isoformat()
        }
    
    def _table_to_text(self, table_data: List[List[str]]) -> str:
        """
        Convert table data to searchable text format
        """
        if not table_data:
            return ""
        
        text_parts = []
        for row in table_data:
            text_parts.append(" | ".join(str(cell) for cell in row))
        
        return "\n".join(text_parts)
