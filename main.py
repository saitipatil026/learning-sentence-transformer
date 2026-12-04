from sentence_transformers import SentenceTransformer, util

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
cos_sim = util.cos_sim(em, em)

all_combinations = []

for i in range(len(cos_sim)-1):
    for j in range(i+1, len(cos_sim)):
        all_combinations.append((cos_sim[i][j], i, j))

all_combinations = sorted(all_combinations, key=lambda x: x[0], reverse=True)

print("Most similar sentences are : ")
for s, i, j in all_combinations[:5]:
    print(sentences1[i], " ", sentences1[j], " ", cos_sim[i][j])

