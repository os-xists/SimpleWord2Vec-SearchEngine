# Semantic Search Engine for Mama Ngozi Chop House

A small semantic search engine built for **Mama Ngozi Chop House** (a local Nigerian food vendor / restaurant in Lagos), compared against traditional keyword search.

## Project Structure
- `search_engine.py`: Python script containing the full implementation (Data creation, Word2Vec training, ChromaDB vector storage, Keyword Search, Test Queries, and Evaluation Table).
- `SearchEngine.ipynb`: Jupyter Notebook version of the search engine for interactive execution.
- `tasks.md`: Original task instructions and prompt requirements.
- `README.md`: This documentation file.

---

## Task Breakdown & Implementation Details

### Task 1: Create Your Data
- **10 FAQs**: Each has an `id`, `category`, and `text` (lowercase, no punctuation).
- **8 Background Sentences**: Everyday phrasing used to train robust word embeddings (lowercase, no punctuation).

### Task 2: Build the Search Engine
1. **Word2Vec**: Trained a Gensim `Word2Vec` model (`vector_size=50`, `window=5`, `min_count=1`) on the combined corpus of FAQs and background sentences.
2. **Sentence Vectors**: Generated sentence embeddings for each FAQ by averaging the vectors of its constituent words.
3. **ChromaDB**: Stored **only the FAQs** in an ephemeral ChromaDB collection using cosine distance (`hnsw:space: cosine`).

### Task 3: Test It & Comparison
4 customer questions were tested against both Semantic Search and Keyword Search (at least 2 sharing no important overlapping words with their expected FAQs).

| Question | Expected FAQ | Semantic top result | Keyword top result | Which did better? |
|---|---|---|---|---|
| `how much is one plate of rice and chicken` | `faq_3` | `faq_3: a plate of jollof rice with ... (dist: 0.030)` | `faq_3: a plate of jollof rice with...` | Both |
| `can i get swallow and local soup delivered to my office` | `faq_2` | `faq_2: we deliver food across lek... (dist: 0.165)` | `faq_2: we deliver food across lek...` | Both |
| `is there any place to host my wedding reception feast` | `faq_6` | `faq_6: we handle outdoor catering ... (dist: 0.354)` | `faq_1: we sell jollof rice fried ri...` | Semantic Search |
| `do you guys have meals suitable for weight watchers who avoid meat` | `faq_9` | `faq_9: we prepare vegetarian opti... (dist: 0.442)` | `faq_1: we sell jollof rice fried ri...` | Semantic Search |

### Task 4: Reflection
Semantic search successfully matched paraphrase-heavy questions (such as wedding reception feasts or dietary weight watcher needs) where keyword search failed completely due to lack of exact word overlap. Keyword search only succeeded when direct keyword matches were present.

### Bonus: Distance Threshold & Fallback
A distance limit threshold of **`0.65`** was implemented on cosine distance. If the nearest neighbor's cosine distance exceeds `0.65`, the system prints `"I'm not sure, please contact support"` instead of returning an irrelevant match.

---

## How to Run

### Python Script:
```bash
python search_engine.py
```

### Jupyter Notebook:
```bash
jupyter notebook SearchEngine.ipynb
```
