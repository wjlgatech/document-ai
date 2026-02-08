import logging
from typing import Dict, Any, List
import pytesseract
from PIL import Image
import spacy
import transformers

class DocumentProcessor:
    def __init__(self, model_name: str = "deepai/document-understanding"):
        """
        Initialize the Document AI Processor
        
        :param model_name: Pre-trained model for document understanding
        """
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        
        # Load pre-trained models
        self.nlp = spacy.load("en_core_web_sm")
        self.model = transformers.pipeline("document-question-answering", model=model_name)
        
    def extract_text(self, document_path: str) -> str:
        """
        Extract raw text from document
        
        :param document_path: Path to the document
        :return: Extracted text
        """
        try:
            image = Image.open(document_path)
            raw_text = pytesseract.image_to_string(image)
            return raw_text
        except Exception as e:
            self.logger.error(f"Text extraction failed: {e}")
            return ""
    
    def semantic_analysis(self, text: str) -> Dict[str, Any]:
        """
        Perform semantic analysis on extracted text
        
        :param text: Input text
        :return: Semantic insights
        """
        doc = self.nlp(text)
        
        insights = {
            "entities": [(ent.text, ent.label_) for ent in doc.ents],
            "key_phrases": [chunk.text for chunk in doc.noun_chunks],
            "sentiment": self._analyze_sentiment(text)
        }
        
        return insights
    
    def _analyze_sentiment(self, text: str) -> str:
        """
        Simple sentiment analysis
        
        :param text: Input text
        :return: Sentiment label
        """
        try:
            result = self.model(text)
            return result[0]['label']
        except Exception as e:
            self.logger.warning(f"Sentiment analysis failed: {e}")
            return "neutral"
    
    def process_document(self, document_path: str) -> Dict[str, Any]:
        """
        Full document processing pipeline
        
        :param document_path: Path to the document
        :return: Comprehensive document insights
        """
        self.logger.info(f"Processing document: {document_path}")
        
        raw_text = self.extract_text(document_path)
        semantic_insights = self.semantic_analysis(raw_text)
        
        return {
            "raw_text": raw_text,
            "semantic_insights": semantic_insights
        }

def main():
    processor = DocumentProcessor()
    document_path = "sample_documents/test_document.png"
    results = processor.process_document(document_path)
    print(results)

if __name__ == "__main__":
    main()