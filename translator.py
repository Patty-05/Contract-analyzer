"""
Translation module for converting English text to Tamil.
Uses deep-translator library for reliable translation.
"""

from deep_translator import GoogleTranslator
import re


class TamilTranslator:
    """Translator class for English to Tamil translation."""
    
    def __init__(self):
        """Initialize the translator."""
        self.translator = GoogleTranslator(source='en', target='ta')
    
    def translate_text(self, text: str, chunk_size: int = 4500) -> str:
        """
        Translate English text to Tamil.
        
        Args:
            text: English text to translate
            chunk_size: Maximum characters per chunk (Google Translate limit is ~5000)
        
        Returns:
            Translated text in Tamil
        """
        if not text or not text.strip():
            return ""
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # If text is short enough, translate directly
        if len(text) <= chunk_size:
            try:
                translated = self.translator.translate(text)
                return translated
            except Exception as e:
                return f"Translation error: {str(e)}"
        
        # For longer texts, split into sentences and translate in chunks
        sentences = re.split(r'(?<=[.!?])\s+', text)
        translated_parts = []
        current_chunk = ""
        
        for sentence in sentences:
            # Check if adding this sentence would exceed chunk size
            if len(current_chunk) + len(sentence) + 1 > chunk_size:
                if current_chunk:
                    try:
                        translated_chunk = self.translator.translate(current_chunk.strip())
                        translated_parts.append(translated_chunk)
                    except Exception as e:
                        translated_parts.append(f"[Translation error: {str(e)}]")
                    current_chunk = sentence
                else:
                    # Sentence is too long, translate it alone
                    try:
                        translated_chunk = self.translator.translate(sentence)
                        translated_parts.append(translated_chunk)
                    except Exception as e:
                        translated_parts.append(f"[Translation error: {str(e)}]")
            else:
                current_chunk += " " + sentence if current_chunk else sentence
        
        # Translate remaining chunk
        if current_chunk:
            try:
                translated_chunk = self.translator.translate(current_chunk.strip())
                translated_parts.append(translated_chunk)
            except Exception as e:
                translated_parts.append(f"[Translation error: {str(e)}]")
        
        return " ".join(translated_parts)
    
    def translate_clauses(self, clauses: list) -> list:
        """
        Translate a list of clauses from English to Tamil.
        
        Args:
            clauses: List of English clause strings
        
        Returns:
            List of translated Tamil clauses
        """
        translated_clauses = []
        for i, clause in enumerate(clauses):
            try:
                translated = self.translate_text(clause)
                translated_clauses.append(translated)
            except Exception as e:
                translated_clauses.append(f"[Translation error for clause {i+1}: {str(e)}]")
        return translated_clauses

