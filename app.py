import streamlit as st
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="College FAQ Chatbot",
    page_icon="🎓"
)

st.title("🎓 College FAQ Chatbot")
st.write("Welcome! Ask me anything about our college.")

# Load FAQ data
with open("faqs.json", "r", encoding="utf-8") as file:
    data = json.load(file)

faqs = data["faqs"]

questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]

# Prepare question matching model
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User input
user_question = st.chat_input("Type your question here...")

if user_question:
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    user_vector = vectorizer.transform([user_question])
    similarity = cosine_similarity(
        user_vector, question_vectors
    )

    best_match = similarity.argmax()
    score = similarity[0][best_match]

    if score >= 0.25:
        response = answers[best_match]
    else:
        response = "Sorry, I couldn't understand your question. Please try asking differently."

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    st.rerun()