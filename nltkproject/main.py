from transformers import T5ForConditionalGeneration, T5Tokenizer
from sentence_transformers import SentenceTransformer, util

# -----------------------------
# Load Models
# -----------------------------
# Paraphrasing model (T5)
t5_model = T5ForConditionalGeneration.from_pretrained("Vamsi/T5_Paraphrase_Paws")
t5_tokenizer = T5Tokenizer.from_pretrained("Vamsi/T5_Paraphrase_Paws")

# Similarity model (Sentence-BERT)
sim_model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# Paraphrasing Function
# -----------------------------
def paraphrase(text):
    input_text = "paraphrase: " + text

    encoding = t5_tokenizer(
        input_text,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"]
    attention_masks = encoding["attention_mask"]

    outputs = t5_model.generate(
    input_ids=input_ids,
    attention_mask=attention_masks,
    max_length=128,
    do_sample=True,
    top_p=0.92,
    top_k=50,
    temperature=1.6,
    num_beams=1,
    num_return_sequences=1
)

    return t5_tokenizer.decode(outputs[0], skip_special_tokens=True)

# -----------------------------
# Similarity Function
# -----------------------------
def similarity(text1, text2):
    embeddings = sim_model.encode([text1, text2], convert_to_tensor=True)
    score = util.cos_sim(embeddings[0], embeddings[1])
    return score.item()

while True:
    input_sentence = input("\nEnter a sentence (or type 'exit' to quit): ")

    if input_sentence.lower() == "exit":
        print("Goodbye!")
        break

    generated = paraphrase(input_sentence)
    score = similarity(input_sentence, generated)

    print("\nOriginal:", input_sentence)
    print("Paraphrased:", generated)
    print("Similarity Score:", score)
