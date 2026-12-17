# Build a Search Engine for a Business You Know

Build a small semantic search engine for a Nigerian business of your choice (a food vendor, pharmacy, school, transport company...), then compare it with keyword search. Do not use the fashion store from class.

You may reuse the code from the class notebook. The data, questions and explanations must be your own.

## Task 1: Create Your Data

Write:

- **10 FAQs**, each with an `id`, `category` and `text`
- **8 background sentences** that say similar things in everyday words

Use lowercase and no punctuation, as we did in class.

## Task 2: Build the Search Engine

1. Train a Word2Vec model on your FAQs and background sentences together.
2. Turn each FAQ into a sentence vector.
3. Store **only the FAQs** in a ChromaDB collection that uses cosine distance.

## Task 3: Test It

Write **4 customer questions**. At least 2 must share no important words with the FAQ that answers them.

Run each question through semantic search and keyword search, then fill in this table:

| Question | Expected FAQ | Semantic top result | Keyword top result | Which did better? |
|---|---|---|---|---|
| | | | | |

> **Hint:** your model ignores words it never saw in training. If a question uses a new word, make sure that word appears in your background sentences.

## Task 4: Reflect

In 4–6 sentences: Where did semantic search do better? Where did it fail, and why? What would you change to improve it?

## Bonus

If the best match is too far away, print `"I'm not sure, please contact support"` instead of a result. Explain how you chose your distance limit.
