# Research Answers

## 1. When is RAG better than long-context prompting? When is it worse?

RAG is a good fit when a system must answer questions over a large, changing,
or access-controlled collection. Instead of placing every document in every
prompt, it searches an index and gives the model a small set of relevant
passages. This can reduce prompt size and makes it easier to show which source
supports an answer. Updating the collection can also be as simple as
re-indexing, rather than changing a model's parameters. The original RAG work
describes this combination of parametric language-model memory and an
explicitly retrievable non-parametric memory [1].

Long-context prompting can be better when the complete, relevant material is
small enough to fit comfortably in the context window and the task depends on
relationships spread throughout it—for example, comparing clauses in a single
short contract. It avoids retrieval errors and the work of maintaining an
index. RAG can be worse if the retriever misses a crucial passage, returns
near-matches, or splits evidence so that a multi-step argument is lost. It also
adds indexing, retrieval, and citation-quality concerns. Conversely, a long
prompt is not automatically reliable: the “Lost in the Middle” study found
that some tested models used relevant information less reliably when it was
buried in the middle of long inputs [2]. The practical choice depends on corpus
size, update frequency, evidence requirements, and measured retrieval quality;
some applications combine both strategies.

## 2. What is HyDE? Explain it with a small practical example.

Hypothetical Document Embeddings (HyDE) is a query-time retrieval technique
that first asks a language model to draft a hypothetical answer-like document
for the user's question. A dense encoder embeds that generated text, and the
system searches for real corpus passages whose embeddings are nearby. The
hypothetical text is a retrieval aid—not evidence and not a final answer.
Gao, Ma, Lin, and Callan describe this as using a generated document to
identify a useful region of the corpus embedding space; retrieval then grounds
the process in actual documents [3].

For example, a user asks, “How does the system recover if a network link
fails?” The corpus might describe “failover,” “heartbeat checks,” and
“secondary nodes,” but never use the exact phrase “recover if a link fails.”
A HyDE model might draft a short paragraph mentioning monitoring and switching
to a backup link. That draft's embedding can be closer to the relevant
failover passages than the original question's embedding. The retriever returns
the actual passages, and the final answer should cite those passages—not the
hypothetical paragraph. HyDE can help bridge vocabulary mismatch, but a
hypothetical draft may contain false details; using it as if it were a source
would be unsafe.

## 3. Compare cosine similarity, dot-product similarity, and Euclidean distance. Which does Chroma use by default?

Cosine similarity compares the angle between two vectors. It emphasizes
direction and largely ignores vector length, which is useful when embedding
magnitude is not meaningful. Dot product multiplies corresponding components
and sums them; it reflects both alignment and vector magnitude, so a large
norm can affect ranking. Euclidean distance measures straight-line separation
between vector points. For normalized vectors, these measures can produce
closely related rankings, but for unnormalized vectors they may differ. The
best choice depends on how the embedding model was trained and whether its
vectors are normalized.

Chroma's current single-node HNSW collection configuration uses `l2` by
default. Chroma defines this as **squared L2 distance**, \(\sum_i(a_i-b_i)^2\),
not the square-rooted Euclidean distance; smaller distance means closer
vectors. It also supports `cosine` and `ip` (inner product) spaces [4]. These
are distance values, not always “similarity scores” where larger is better:
for example, Chroma's cosine distance is one minus cosine similarity, and its
inner-product distance is one minus the dot product. When choosing a metric,
check both the model's embedding conventions and the vector database's exact
distance definition.

## 4. What is Microsoft GraphRAG? What problem does it solve that traditional vector RAG does not?

Microsoft GraphRAG is a retrieval-augmented approach that first extracts
entities and relationships from a document collection into a knowledge graph,
clusters that graph into communities, and creates summaries of those
communities. At question time, its search methods use graph structure and
summaries as well as text units, rather than relying only on nearest-neighbor
matches to individual text chunks [5].

This design targets questions that require connecting evidence scattered
across a collection or understanding its overall themes. A plain vector
retriever may return passages individually similar to “Which teams are
connected to this project?”, but miss indirect links spread over multiple
documents. Graph relationships can make those links explicit, while community
summaries can support corpus-level questions such as “What are the major
recurring risks?” Microsoft describes these as weaknesses of baseline
vector-based RAG: connecting the dots across disparate information and
answering holistic questions about a dataset [5]. GraphRAG is not automatically
better for every question: graph extraction and summarization add indexing
cost, complexity, and possible extraction errors. A simple fact lookup may
still be served more cheaply by ordinary vector search.

## References

1. Patrick Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” 2020. https://arxiv.org/abs/2005.11401
2. Nelson F. Liu et al., “Lost in the Middle: How Language Models Use Long Contexts,” TACL, 2023. https://arxiv.org/abs/2307.03172
3. Luyu Gao, Xueguang Ma, Jimmy Lin, and Jamie Callan, “Precise Zero-Shot Dense Retrieval without Relevance Labels” (HyDE), 2022. https://arxiv.org/abs/2212.10496
4. Chroma documentation, “Configure Collections” (HNSW distance functions and defaults). https://docs.trychroma.com/docs/collections/configure
5. Microsoft Research, “GraphRAG: Unlocking LLM discovery on narrative private data,” 2024. https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data/
