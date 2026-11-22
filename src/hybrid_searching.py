from .semantic_searching import SemanticSearching
from .lexical_searching import LexicalSearching

class HybridSearching(SemanticSearching, LexicalSearching):
    def __init__(self):
        super().__init__()
