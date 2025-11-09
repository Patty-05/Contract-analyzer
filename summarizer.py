from typing import List

try:
    from transformers import pipeline
except Exception:
    pipeline = None

try:
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.summarizers.text_rank import TextRankSummarizer
except Exception:
    PlaintextParser = None
    Tokenizer = None
    TextRankSummarizer = None


class Summarizer:
    def __init__(self):
        self.llm = None
        if pipeline:
            try:
                self.llm = pipeline("summarization", model="facebook/bart-large-cnn")
            except Exception:
                self.llm = None

    def summarize_text(self, text: str, max_sentences: int = 3) -> str:
        if self.llm:
            try:
                out = self.llm(text[:3000], max_length=180, min_length=60, do_sample=False)
                return out[0]["summary_text"].strip()
            except Exception:
                pass
        if PlaintextParser and TextRankSummarizer:
            parser = PlaintextParser.from_string(text, Tokenizer("english"))
            summarizer = TextRankSummarizer()
            sentences = summarizer(parser.document, max_sentences)
            return " ".join(str(s) for s in sentences)
        return text[:350] + ("..." if len(text) > 350 else "")

    def summarize_clauses(self, clauses: List[str], max_items: int = 5) -> List[str]:
        outputs = []
        for c in clauses[:max_items]:
            outputs.append(self.summarize_text(c, max_sentences=2))
        return outputs 