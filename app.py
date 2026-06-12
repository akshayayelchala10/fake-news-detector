import streamlit as st
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# Load model

def load_model():
    tokenizer = DistilBertTokenizer.from_pretrained("fake_news_model")
    model = DistilBertForSequenceClassification.from_pretrained("fake_news_model")
    return tokenizer, model

tokenizer, model = load_model()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def predict(text):
    inputs = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)

    probs = torch.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs, dim=1).item()

    return pred, probs.cpu().numpy()

# UI
st.title("📰 Fake News Detector")

user_input = st.text_area("Enter news text:")

if st.button("Check"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        prediction, probs = predict(user_input)

        if prediction == 1:
            st.success("✅ Real News")
        else:
            st.error("❌ Fake News")

        st.write("Confidence:", probs)