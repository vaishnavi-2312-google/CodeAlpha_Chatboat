import tkinter as tk
from tkinter import scrolledtext
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
import string

nltk.download("punkt")
nltk.download("stopwords")

faqs = {
    "What is the Smart Study Planner App?":
        "It is a study planning app that helps students schedule subjects, track progress, and stay consistent.",
    "Do I need an account to use the app?":
        "You can use it without an account, but creating one enables cloud backup and syncing.",
    "Can I add multiple subjects?":
        "Yes, you can add unlimited subjects and customize study time for each one.",
    "Does the app send reminders?":
        "Yes, the app sends notifications so you don’t miss your study sessions.",
    "Can the app track my progress?":
        "Yes! It tracks completed study tasks, pending work, and total study hours.",
}

questions = list(faqs.keys())
answers = list(faqs.values())

stop_words = set(stopwords.words("english"))

def preprocess(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words and w not in string.punctuation]
    return " ".join(tokens)

clean_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(clean_questions)

def get_best_match(user_query):
    user_clean = preprocess(user_query)
    user_vector = vectorizer.transform([user_clean])
    similarity = cosine_similarity(user_vector, faq_vectors)[0]
    best_index = similarity.argmax()
    if similarity[best_index] < 0.2:
        return "I'm not sure about that yet 🤔. Can you try asking in another way?"
    return answers[best_index]

root = tk.Tk()
root.title("AI FAQ Chatbot")
root.geometry("500x700")
root.config(bg="#0F0F0F")

header = tk.Label(root, text="🤖 Smart Study Chatbot", fg="white",
                  bg="#1A1A1A", font=("Segoe UI", 16, "bold"), pady=15)
header.pack(fill="x")

chat_frame = tk.Frame(root, bg="#121212")
chat_frame.pack(fill="both", expand=True)

chat_area = scrolledtext.ScrolledText(chat_frame, wrap=tk.WORD, font=("Segoe UI", 12),
                                      bg="#121212", fg="white", bd=0, padx=10, pady=10)
chat_area.pack(fill="both", expand=True)
chat_area.config(state='disabled')

def insert_user_message(text):
    chat_area.config(state='normal')
    chat_area.insert(tk.END, f"\nYou:\n", "user_name")
    chat_area.insert(tk.END, f"{text}\n", "user_msg")
    chat_area.tag_config("user_msg", background="#1E88E5", foreground="white",
                         font=("Segoe UI", 12), spacing1=5, spacing3=5,
                         justify="right", lmargin1=150, rmargin=10)
    chat_area.tag_config("user_name", foreground="#64B5F6",
                         font=("Segoe UI", 10, "bold"), justify="right",
                         lmargin1=150, rmargin=10)
    chat_area.config(state='disabled')

def insert_bot_message(text):
    chat_area.config(state='normal')
    chat_area.insert(tk.END, f"\nBot:\n", "bot_name")
    chat_area.insert(tk.END, f"{text}\n", "bot_msg")
    chat_area.tag_config("bot_msg", background="#2E7D32", foreground="white",
                         font=("Segoe UI", 12), spacing1=5, spacing3=5,
                         justify="left", lmargin1=10, rmargin=150)
    chat_area.tag_config("bot_name", foreground="#81C784",
                         font=("Segoe UI", 10, "bold"), justify="left",
                         lmargin1=10, rmargin=150)
    chat_area.config(state='disabled')
    chat_area.yview(tk.END)

def send_message():
    user_msg = entry_box.get().strip()
    if not user_msg:
        return
    insert_user_message(user_msg)
    entry_box.delete(0, tk.END)
    bot_reply = get_best_match(user_msg)
    insert_bot_message(bot_reply)

entry_box = tk.Entry(root, font=("Segoe UI", 14),
                     bg="#E0E0E0", fg="black", bd=2, relief="solid")
entry_box.pack(padx=10, pady=10, fill="x")

send_btn = tk.Button(root, text="Send", command=send_message,
                     font=("Segoe UI", 14, "bold"), bg="#00C853",
                     fg="white", padx=10, pady=5)
send_btn.pack(pady=5)

root.mainloop()