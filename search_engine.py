import numpy as np
from gensim.models import Word2Vec
import chromadb

faqs = [
    {"id": "faq_1", "category": "menu", "text": "we sell jollof rice fried rice egusi soup pounded yam pepper soup and assorted meat"},
    {"id": "faq_2", "category": "delivery", "text": "we deliver food across lekki victoria island and ikoyi within forty minutes"},
    {"id": "faq_3", "category": "pricing", "text": "a plate of jollof rice with chicken costs two thousand five hundred naira"},
    {"id": "faq_4", "category": "hours", "text": "our restaurant opens daily from eight in the morning till ten in the evening"},
    {"id": "faq_5", "category": "payment", "text": "we accept bank transfers cash payments and point of sale card transactions"},
    {"id": "faq_6", "category": "catering", "text": "we handle outdoor catering services for weddings birthdays and corporate events"},
    {"id": "faq_7", "category": "location", "text": "our main kitchen is located at number twelve admiralty way lekki phase one"},
    {"id": "faq_8", "category": "reservation", "text": "you can book a table in advance by calling our customer service hotline"},
    {"id": "faq_9", "category": "dietary", "text": "we prepare vegetarian options and special dietary meals upon early request"},
    {"id": "faq_10", "category": "packaging", "text": "all takeaway meals are packed in hygienic microwave safe plastic containers"}
]

background_sentences = [
    "people love eating hot local dishes like swallow and soup during lunch hours",
    "dispatch riders take takeaway parcels quickly to hungry customers at home or office",
    "our tasty meals are very affordable and budget friendly for everyone",
    "hungry workers order breakfast and dinner from our kitchen every single day",
    "buyers can pay with mobile apps or debit cards when buying delicious food",
    "big parties and naming ceremonies require bulk food supplies and nice cooking",
    "visitors easily find our eatery right on the main street in the city",
    "fresh ingredients and clean vegetables make every local recipe taste wonderful"
]

print("Created FAQs and background sentences.")

corpus = [item["text"].split() for item in faqs] + [sent.split() for sent in background_sentences]
w2v_model = Word2Vec(sentences=corpus, vector_size=50, window=5, min_count=1, workers=1)

def get_sentence_vector(text, model, vector_size=50):
    words = text.split()
    valid_words = [w for w in words if w in model.wv]
    if not valid_words:
        return np.zeros(vector_size)
    return np.mean([model.wv[w] for w in valid_words], axis=0)

faq_vectors = [get_sentence_vector(faq["text"], w2v_model).tolist() for faq in faqs]

chroma_client = chromadb.EphemeralClient()
collection = chroma_client.create_collection(name="mama_ngozi_faqs", metadata={"hnsw:space": "cosine"})

collection.add(
    ids=[faq["id"] for faq in faqs],
    embeddings=faq_vectors,
    documents=[faq["text"] for faq in faqs],
    metadatas=[{"category": faq["category"]} for faq in faqs]
)

print("Stored in ChromaDB.")

questions = [
    {"q": "how much is one plate of rice and chicken", "expected_id": "faq_3"},
    {"q": "can i get swallow and local soup delivered to my office", "expected_id": "faq_2"},
    {"q": "is there any place to host my wedding reception feast", "expected_id": "faq_6"},
    {"q": "do you guys have meals suitable for weight watchers who avoid meat", "expected_id": "faq_9"}
]

def keyword_search(query, faqs):
    q_words = set(query.split())
    best_match = None
    max_overlap = -1
    for faq in faqs:
        f_words = set(faq["text"].split())
        overlap = len(q_words.intersection(f_words))
        if overlap > max_overlap:
            max_overlap = overlap
            best_match = faq
    return best_match

print("--- SEARCH COMPARISON TEST ---")
comparison_results = []
DISTANCE_LIMIT = 0.65

for item in questions:
    q_text = item["q"]
    expected_id = item["expected_id"]
    
    q_vec = get_sentence_vector(q_text, w2v_model).tolist()
    results = collection.query(query_embeddings=[q_vec], n_results=1)
    
    sem_id = results["ids"][0][0]
    sem_doc = results["documents"][0][0]
    sem_distance = results["distances"][0][0]
    
    if sem_distance > DISTANCE_LIMIT:
        sem_display = "I'm not sure, please contact support"
    else:
        sem_display = f"{sem_id}: {sem_doc[:30]}... (dist: {sem_distance:.3f})"
        
    kw_match = keyword_search(q_text, faqs)
    kw_display = f"{kw_match['id']}: {kw_match['text'][:30]}..."
    
    sem_correct = (sem_id == expected_id and sem_distance <= DISTANCE_LIMIT)
    kw_correct = (kw_match['id'] == expected_id)
    
    if sem_correct and not kw_correct:
        winner = "Semantic Search"
    elif kw_correct and not sem_correct:
        winner = "Keyword Search"
    elif sem_correct and kw_correct:
        winner = "Both"
    else:
        winner = "Neither"
        
    comparison_results.append({
        'question': q_text,
        'expected': expected_id,
        'semantic': sem_display,
        'keyword': kw_display,
        'winner': winner
    })
    
    print(f"Q: {q_text}")
    print(f"  Expected: {expected_id}")
    print(f"  Semantic: {sem_display}")
    print(f"  Keyword:  {kw_display}")
    print(f"  Winner:   {winner}")

print("| Question | Expected FAQ | Semantic top result | Keyword top result | Which did better? |")
print("|---|---|---|---|---|")
for r in comparison_results:
    print(f"| {r['question']} | {r['expected']} | {r['semantic']} | {r['keyword']} | {r['winner']} |")

