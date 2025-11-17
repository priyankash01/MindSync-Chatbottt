# chatbot_app.py
import os
import uuid
import time
import pickle
import streamlit as st
import torch
from transformers import DistilBertForSequenceClassification
from gtts import gTTS
from html import escape
import gdown

# -----------------------
# CONFIG & MODEL DOWNLOAD
# -----------------------
st.set_page_config(page_title="MindSync Chatbot", page_icon="🧠", layout="centered")

FILE_ID = "1yM0vuDR4K1PxutnQ3dSs2j9T39H9gjq5"
DRIVE_URL = "https://drive.google.com/uc?id=1yM0vuDR4K1PxutnQ3dSs2j9T39H9gjq5"

if not os.path.exists("mind_sync_model.pt"):
    with st.spinner("Downloading model — this may take a few minutes..."):
        gdown.download(DRIVE_URL, "mind_sync_model.pt", quiet=False)

# -----------------------
# LOAD TOKENIZER & LABELS
# -----------------------
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)
with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_labels = len(le.classes_)
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=num_labels)
model.load_state_dict(torch.load("mind_sync_model.pt", map_location=device))
model.to(device)
model.eval()

# -----------------------
# RESPONSES, COLORS & VIDEO LINKS
# -----------------------
responses = {
    "joy": ("That's wonderful! 😄 Keep enjoying the little moments.", "#FFD700",
            "https://www.youtube.com/watch?v=d-diB65scQU"),  # happy video
    "sadness": ("I'm here for you. It's okay to feel sad sometimes. 😢", "#87CEFA",
                "https://youtu.be/zoFLbJ_09aM?si=IGXoaEBP2aDEc685"),  # relaxing lo-fi
    "anger": ("I understand your frustration. Take a deep breath. 😡", "#FF6347",
              "https://www.youtube.com/watch?v=ZToicYcHIOU"),  # calming video
    "fear": ("It's normal to feel scared. You're not alone. 😨", "#9370DB",
             "https://www.youtube.com/watch?v=lFcSrYw-ARY"),  # calming meditation
    "love": ("Love is beautiful! Spread it around. ❤️", "#FF69B4",
             "https://www.youtube.com/watch?v=V1Pl8CzNzCw"),  # romantic music
    "neutral": ("I see. Tell me more if you want. 🙂", "#D3D3D3",
                "https://youtu.be/Jg0aGTKH6Ls?si=KP59C1c7NNOGyrNc"),  # chill video
    "surprise": ("Wow! That's surprising! 😲", "#FFA500",
                 "https://www.youtube.com/watch?v=2OEL4P1Rz04"),  # upbeat
    "disgust": ("I understand, that's unpleasant. 🤢", "#8B0000",
                "https://youtu.be/Jg0aGTKH6Ls?si=KP59C1c7NNOGyrNc"),  # calming
}

crisis_keywords = ["suicide", "die", "kill myself", "hurt myself", "hopeless", "end it"]
stress_keywords = ["stress", "stressed", "overthinking", "anxious", "anxiety", "panic", "tension"]

# -----------------------
# PHQ-9 setup
# -----------------------
PHQ9_QUESTIONS = [
    "In the last 2 weeks, how often have you had little interest or pleasure in doing things?",
    "Feeling down, depressed, or hopeless?",
    "Trouble falling or staying asleep, or sleeping too much?",
    "Feeling tired or having little energy?",
    "Poor appetite or overeating?",
    "Feeling bad about yourself — or that you are a failure?",
    "Trouble concentrating on things?",
    "Moving or speaking slowly OR being fidgety/restless?",
    "Thoughts that you would be better off dead or of hurting yourself?",
]

# -----------------------
# Session state
# -----------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "phq_mode" not in st.session_state:
    st.session_state.phq_mode = False
    st.session_state.phq_step = 0
    st.session_state.phq_scores = []

# -----------------------
# Utility functions
# -----------------------
def predict_emotion(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=64)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).cpu().item()
    return le.inverse_transform([pred])[0]

def speak_text(text):
    tmp_path = f"temp_{uuid.uuid4().hex}.mp3"
    tts = gTTS(text=text, lang="en", slow=False)
    tts.save(tmp_path)
    return tmp_path

def show_floating_emoji(emo="💖"):
    st.markdown(f"<div style='position:fixed;right:32px;bottom:120px;font-size:28px;pointer-events:none;animation: floatUp 2.6s ease-out forwards;'>{escape(emo)}</div>", unsafe_allow_html=True)

# -----------------------
# Header & UI
# -----------------------
st.markdown("<h1 style='color:#ffffff'>MindSync Chatbot</h1>", unsafe_allow_html=True)
st.markdown("<div style='color:#d1d5db'>Type your message. Crisis support will be shown immediately if needed.</div>", unsafe_allow_html=True)

user_input = st.text_input("You:")

typing_placeholder = st.empty()

# -----------------------
# PHQ-9 flow handler
# -----------------------
# Inside handle_phq_input function
def handle_phq_input(answer):
    st.session_state.phq_scores.append(int(answer))
    st.session_state.phq_step += 1
    if st.session_state.phq_step < len(PHQ9_QUESTIONS):
        next_q = PHQ9_QUESTIONS[st.session_state.phq_step]
        bubble_text = next_q + "  (0=None — 3=Nearly every day)"
        st.session_state.chat_history.append(("MindSync (PHQ)", bubble_text, "#1E3A8A"))  # readable blue
        # voice for PHQ question
        audio_path = speak_text(next_q)
        st.session_state.chat_history.append(("MindSync-Audio", audio_path))
    else:
        total = sum(st.session_state.phq_scores)
        st.session_state.phq_mode = False
        st.session_state.phq_step = 0
        st.session_state.phq_scores = []
        result_text = f"PHQ-9 Total Score: {total}/27\n"
        if total <= 4:
            result_text += "Minimal or none — self care recommended."
        elif total <= 9:
            result_text += "Mild — consider self-care and watchful follow up."
        elif total <= 14:
            result_text += "Moderate — consider talking to a professional."
        elif total <= 19:
            result_text += "Moderately severe — seek professional help."
        else:
            result_text += "Severe — please contact emergency services / mental health professional immediately."
        st.session_state.chat_history.append(("MindSync (PHQ)", result_text, "#1E3A8A"))  # readable blue
        # voice for result
        audio_path = speak_text(result_text)
        st.session_state.chat_history.append(("MindSync-Audio", audio_path))


# -----------------------
# Main interaction
# -----------------------
if user_input:
    user_text = user_input.strip()
    st.session_state.chat_history.append(("You", user_text, "#ffffff"))

    if any(k in user_text.lower() for k in crisis_keywords):
        crisis_msg = ("🚨 It sounds like you're going through a difficult time.\n\n"
                      "If you are in immediate danger, please contact your local emergency services.\n"
                      "National Helpline (India): 1800-599-0019\n\n"
                      "I will ask a few brief questions (PHQ-9) to understand how you're doing. Please reply with 0–3.")
        st.session_state.chat_history.append(("MindSync", crisis_msg, "#FF0000"))
        st.session_state.phq_mode = True
        st.session_state.phq_step = 0
        st.session_state.phq_scores = []
        st.session_state.chat_history.append(("MindSync (PHQ)", PHQ9_QUESTIONS[0] + "  (0=None — 3=Nearly every day)", "#d1d5db"))
        audio_path = speak_text("Please contact the national helpline. I will ask some questions now.")
        st.session_state.chat_history.append(("MindSync-Audio", audio_path))

    elif any(k in user_text.lower() for k in stress_keywords):
        tip = ("I hear you — that sounds stressful. Here is a short calming playlist:\n"
               "▶️ https://youtu.be/jfKfPfyJRdk\n\n"
               "Try 5 deep breaths with me. Inhale — hold — exhale.")
        st.session_state.chat_history.append(("MindSync", tip, "#6B7280"))
        show_floating_emoji("🌿")
        audio_path = speak_text("I hear that you are stressed. I recommend a short calming video.")
        st.session_state.chat_history.append(("MindSync-Audio", audio_path))

    elif st.session_state.phq_mode:
        ans = user_text
        if ans not in ["0", "1", "2", "3"]:
            st.session_state.chat_history.append(("MindSync", "Please answer with 0, 1, 2 or 3 for the PHQ question.", "#6B7280"))
        else:
            handle_phq_input(ans)

    else:
        typing_placeholder.markdown("<div class='typing'><span></span><span></span><span></span></div>", unsafe_allow_html=True)
        time.sleep(0.9)
        typing_placeholder.empty()

        emotion = predict_emotion(user_text)
        reply, color, video_url = responses.get(emotion, ("I understand. Tell me more.", "#D3D3D3", "https://www.youtube.com/watch?v=5qap5aO4i9A"))
        st.session_state.chat_history.append(("MindSync", reply, color))

        # Floating emoji
        emoji_map = {"joy":"😊", "sadness":"💧", "anger":"😠", "love":"❤️"}
        show_floating_emoji(emoji_map.get(emotion, "✨"))

        # Voice reply
        audio_path = speak_text(reply)
        st.session_state.chat_history.append(("MindSync-Audio", audio_path))

        # Add relaxing video link
        video_reply = f'🎵 Relaxing video for you: <a href="{video_url}" target="_blank">Click to watch</a>'
        st.session_state.chat_history.append(("MindSync", video_reply, "#D3D3D3"))

# -----------------------
# Render chat history
# -----------------------
for item in st.session_state.chat_history:
    if len(item) == 2:
        speaker, content = item
        color = "#ffffff"
    else:
        speaker, content, color = item

    if speaker == "You":
        safe_content = escape(content)
        st.markdown(f"<div style='background-color:#1f2937;padding:8px;margin:4px;border-radius:8px;color:#ffffff'><b>You:</b> {safe_content}</div>", unsafe_allow_html=True)
    elif speaker.startswith("MindSync"):
        st.markdown(f"<div style='background-color:{color};padding:8px;margin:4px;border-radius:8px;color:#000000'><b>{speaker}:</b> {content}</div>", unsafe_allow_html=True)
    elif speaker == "MindSync-Audio":
        try:
            with open(content, "rb") as audio_file:
                st.audio(audio_file.read(), format="audio/mp3")
        except FileNotFoundError:
            st.warning("Audio file not found.")
        if os.path.exists(content):
            os.remove(content)

# -----------------------
# Floating emoji animation CSS
# -----------------------
st.markdown("""
<style>
@keyframes floatUp {
  0% { transform: translateY(0); opacity: 1; }
  100% { transform: translateY(-220px); opacity: 0; }
}
</style>
""", unsafe_allow_html=True)
