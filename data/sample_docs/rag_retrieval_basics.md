# Retrieval-Augmented Generation Basics

## Chunking
Documents are split into chunks so that only the relevant pieces are placed in the model's prompt. Chunks that are too large dilute relevance; chunks that are too small lose context. Splitting along headings and paragraphs, with a small overlap between neighboring chunks, usually works better than cutting at fixed character counts.

## Embeddings and dense retrieval
An embedding model maps text to a vector so that similar meanings land close together. At query time the question is embedded and the nearest chunk vectors are returned by cosine similarity. Dense retrieval handles paraphrases well but can miss exact identifiers such as error codes or product names.

## Keyword search and hybrid retrieval
BM25 is a lexical ranking function that rewards rare matching terms. Combining BM25 with dense retrieval covers both exact terms and paraphrases. Reciprocal rank fusion merges the two ranked lists by summing 1 divided by a constant plus each item's rank, so it needs no score normalization.

## Contextual retrieval and reranking
Contextual retrieval prepends a short model-written blurb to each chunk describing where it sits in the document, which reduces failed retrievals. A reranker is a second-stage model that rescores the top candidates for precision.

## Evaluating retrieval
Build a golden set of questions with known relevant documents. Measure recall at k, the share of questions where a relevant document appears in the top k results, and mean reciprocal rank, which rewards putting the right document first. Re-measure after every change to chunking or embeddings.
