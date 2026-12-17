"""Stop words ignored during tokenization and lexical search.

This module defines STOP_WORDS, a set of lowercase words that carry little
meaning for retrieval and are filtered out so they do not affect indexing
or scoring. The set is grouped into three categories: common English filler
words, Python syntax and boilerplate tokens, and Markdown, documentation and
license boilerplate terms.
"""

STOP_WORDS = {
    # English filler
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "so", "than",
    "of", "to", "in", "on", "at", "by", "for", "from", "with", "without",
    "into", "onto", "over", "under", "about", "as", "per", "via",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "done", "has", "have", "had", "having",
    "it", "its", "this", "that", "these", "those", "there", "here",
    "i", "you", "he", "she", "we", "they", "me", "my", "your", "our", "their",
    "which", "who", "whom", "whose", "what", "when", "where", "why", "how",
    "can", "could", "may", "might", "must", "shall", "should", "will", "would",
    "not", "no", "yes", "all", "any", "some", "each", "every", "both", "such",
    "also", "just", "only", "very", "more", "most", "other", "another",
    "etc", "eg", "ie", "e.g", "i.e", "use", "used", "using", "see", "note",

    # Python syntax / boilerplate tokens
    "def", "class", "self", "cls", "return", "yield", "import", "from",
    "pass", "lambda", "try", "except", "finally", "raise", "assert",
    "while", "with", "async", "await", "global", "nonlocal", "del",
    "elif", "none", "true", "false", "args", "kwargs", "init", "main",
    "name", "str", "int", "float", "bool", "list", "dict", "tuple", "optional",
    "union", "any", "type", "typing", "isinstance",

    # Markdown / docs / license boilerplate
    "copyright", "license", "licensed", "apache", "spdx", "identifier",
    "software", "distributed", "warranty", "warranties", "conditions",
    "permissions", "limitations", "governing", "obtain", "copy", "http",
    "https", "www", "com", "org", "github", "href", "img", "src", "png",
    "md", "txt", "py", "readme", "todo", "fixme", "table", "contents",
    "example", "examples", "figure", "image", "link", "click", "section",
}
