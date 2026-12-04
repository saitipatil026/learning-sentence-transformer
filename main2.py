from transformers import pipeline

qa_model = pipeline(task="question-answering", model="distilbert/distilbert-base-cased-distilled-squad")

question = "Where do i live"
context = "I live in Istanbul"

result = qa_model(question=question, context=context)

print(result)