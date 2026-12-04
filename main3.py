from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer, util
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences1 = [ 'A man is eating food.',
    'A man is eating a piece of bread.',
    'The girl is carrying a baby.',
    'A man is riding a horse.',
    'A woman is playing violin.',
    'Two men pushed carts through the woods.',
    'A man is riding a white horse on an enclosed ground. ',
    'A monkey is playing drums.',
    'Someone in a gorilla costume is playing a set of drums.'
]

em = model.encode(sentences1)
em = em / np.linalg.norm(em, axis=1, keepdims=True)
cluster_model = KMeans(n_clusters=3)
cluster_model.fit(em)
cluster_assignment = cluster_model.labels_

cluster_sentences = {}
for sent_id, cluster_id in enumerate(cluster_assignment):
    if cluster_id not in cluster_sentences:
        cluster_sentences[cluster_id] = []
    cluster_sentences[cluster_id].append(em[sent_id])

print(cluster_sentences)