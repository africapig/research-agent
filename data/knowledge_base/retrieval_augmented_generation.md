# Retrieval-Augmented Generation (RAG)

## The idea
Retrieval-augmented generation combines a search step with an LLM. Before answering, the system retrieves relevant passages from a document collection or the web and places them in the prompt. The model then answers using that evidence. RAG reduces hallucination, lets the model use private or recent information it was not trained on, and makes it possible to cite sources.

## Retrieval methods
Keyword methods such as BM25 rank documents by how often query terms appear, adjusted for document length and term rarity. They are fast, need no model and work well for exact terms like product codes. Dense retrieval uses embedding models to turn text into vectors and finds passages with similar meaning, which handles synonyms better but needs an embedding model and usually a vector database. Hybrid retrieval combines both and often performs best.

## Chunking
Documents are split into smaller chunks before indexing, for example by headings or by a fixed number of tokens with some overlap. Chunks that are too large dilute relevance; chunks that are too small lose context. Splitting at section headings keeps chunks meaningful and makes citations point to a specific part of a document.

## Citations and grounding
A grounded answer links each claim to the evidence it came from. A common pattern is to number the retrieved passages and instruct the model to cite them inline, for example [1] or [2]. The application can then check that every citation refers to a real retrieved source.

## Evaluating RAG systems
Useful checks include retrieval quality (did the right passages come back?), faithfulness (is the answer supported by the evidence?), and answer relevance (does it address the question?). Small test sets of questions with expected sources are a practical starting point.
