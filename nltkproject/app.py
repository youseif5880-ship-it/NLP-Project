import streamlit as st
from transformers import T5ForConditionalGeneration, T5Tokenizer
from sentence_transformers import SentenceTransformer, util

# -----------------------------
# Load Models (cached automatically)
# -----------------------------
@st.cache_resource
def load_models():
    t5_model = T5ForConditionalGeneration.from_pretrained("Vamsi/T5_Paraphrase_Paws")
    t5_tokenizer = T5Tokenizer.from_pretrained("Vamsi/T5_Paraphrase_Paws")
    sim_model = SentenceTransformer('all-MiniLM-L6-v2')
    return t5_model, t5_tokenizer, sim_model

t5_model, t5_tokenizer, sim_model = load_models()

# -----------------------------
# Functions
# -----------------------------
def paraphrase(text):
    input_text = "paraphrase: " + text

    encoding = t5_tokenizer(
        input_text,
        max_length=128,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    outputs = t5_model.generate(
        input_ids=encoding["input_ids"],
        attention_mask=encoding["attention_mask"],
        max_length=128,
        do_sample=True,
        top_p=0.92,
        top_k=50,
        temperature=1.6,
        num_beams=1
    )

    return t5_tokenizer.decode(outputs[0], skip_special_tokens=True)


def similarity(text1, text2):
    emb = sim_model.encode([text1, text2], convert_to_tensor=True)
    return util.cos_sim(emb[0], emb[1]).item()

# -----------------------------
# UI
# -----------------------------
st.title("🧠 NLP Paraphraser")

text = st.text_area("Enter a sentence:")

if st.button("Paraphrase"):
    if text.strip() == "":
        st.warning("Please enter a sentence")
    else:
        result = paraphrase(text)
        score = similarity(text, result)

        st.subheader("Original")
        st.write(text)

        st.subheader("Paraphrased")
        st.success(result)

        st.subheader("Similarity Score")
        st.write(round(score, 4))