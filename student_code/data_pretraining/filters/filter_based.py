"""
Contains our customly chosen filters
Returning true means keeping the document, false means it is removed.
"""

###################
# generic filters #
###################
# Paywall and homework-aggregator signals that are junk regardless of dataset
_PROMO_PAYWALL_MARKERS = [
    # Paywall markers
    "Sign up to view", "sign up to access", "this preview", "Chegg", "Course Hero",
    # Promo markers
    "click here", "buy now", "add to cart", "subscribe now",
    "free shipping", "limited time", "best price", "sign up for free",
    "follow us on", "like us on", "tweet this",
]

###################
# fineweb filters #
###################
_INFORMATIVE_MARKERS = [
    # factual / encyclopedic
    "according to", "is defined as", "refers to", "consists of",
    "was founded", "is located", "is known as", "is used to",
    "researchers", "scientists", "study", "evidence", "data shows",
    "is classified as", "is characterized by", "is composed of",
    "is associated with", "was established", "is considered",
    "was developed", "has been shown", "it is estimated",
    # explanation / reasoning
    "because", "therefore", "however", "although", "in order to",
    "as a result", "for example", "such as", "furthermore", "in addition",
    "consequently", "this means", "in contrast", "on the other hand",
    "this is because", "which means", "in other words", "to illustrate",
    "it follows that", "notably", "importantly", "specifically",
    # structural / instructional
    "first,", "second,", "third,", "finally,",
    "\n1.", "\n2.", "\n3.", "step 1", "step 2", "step 3",
    "in conclusion", "to summarize", "in summary",
    "the following", "as follows",
    # analytical
    "the purpose of", "in general", "as a whole", "significantly",
]


def fineweb_filter(document: str, record) -> bool:
    # Avoid too short or too long documents
    if len(document) < 500 or 15000 < len(document):
        return False

    # Avoid low quality english (score provided by fineweb)
    if record["language_score"] < 0.9:
        return False

    # Try to find informative content
    hits = sum(1 for m in _INFORMATIVE_MARKERS if m in document.lower())
    if hits < 4:
        return False

    # Avoid typical negative markers
    if any(m in document.lower() for m in _PROMO_PAYWALL_MARKERS):
        return False

    return True


####################
# finemath filters #
####################
_ADVANCED_LATEX = [
    "\\matrix", "\\displaystyle", "\\Rightarrow", "\\binom", "\\partial", "\\int", "\\sum", "\\prod", "\\lim",
    "\\infty", "\\forall", "\\exists", "\\subset", "\\frac{d", "\\begin{align", "\\begin{equation", "\\left",
]

_ADVANCED_VOCABULARY = [
    "corollary", "conjecture", "eigenvalue", "eigenvector", "gradient", "divergence", "congruent", "determinant",
    "det(", "zeta", "sigma", "matrix", "vector", "derivative", "integral"
]

_UNSUITED_MATH_SITES = [
    # OESIS lists pure number sequences and no math instructions
    "OEIS", "On-Line Encyclopedia of Integer Sequences",
    # Slide deck extractions, which are often hard to read HTML code
    "SlideShare", "Successfully reported this slideshow",
    # Promotional content of common homework sides
    "Chegg", "Course Hero", "Mathway",
]


def finemath_filter(document: str, record) -> bool:
    # Avoid too short or too long documents
    if len(document) < 500 or 15000 < len(document):
        return False

    # Avoid typical negative markers
    if any(s in document.lower() for s in _PROMO_PAYWALL_MARKERS):
        return False

    # Avoid advanced latex formatting
    if any(s in document.lower() for s in _ADVANCED_LATEX):
        return False

    # Avoid advanced math vocabulary, as this is probably too hard for us
    if any(s in document.lower() for s in _ADVANCED_VOCABULARY):
        return False

    # Avoid unsuited math sites
    if any(s in document.lower() for s in _UNSUITED_MATH_SITES):
        return False

    return True


######################
# codeparrot filters #
######################
def codeparrot_filter(document: str, record) -> bool:
    # Ensure we have some function definition
    if not "def " in document:
        return False

    # Avoid functions, which only have side effects
    if not "return " in document:
        return False

    # Very long lines could be minified code or inlined data
    if any(len(line) > 400 for line in document.split("\n")):
        return False

    # Low fraction of alphabetical words means the file is mostly symbols/numbers (e.g. data dumps)
    if sum(c.isalpha() for c in document) / len(document) < 0.35:
        return False

    return True
