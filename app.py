import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Page configuration
st.set_page_config(
    page_title="Cambodia Tourism Chatbot",
    page_icon="🏛️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for chat styling
st.markdown("""
<style>
    .chat-container {
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 10px;
    }
    .user-msg {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
        padding: 10px;
        border-radius: 0 10px 10px 10px;
        margin: 5px 0;
    }
    .bot-msg {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
        padding: 10px;
        border-radius: 10px 0 10px 10px;
        margin: 5px 0;
    }
    .confidence-high { color: #4caf50; font-weight: bold; }
    .confidence-medium { color: #ff9800; font-weight: bold; }
    .confidence-low { color: #f44336; font-weight: bold; }
    .sidebar-info { font-size: 0.9em; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_chatbot_artifacts():
    """Load model, tokenizer, and config with caching."""
    model = load_model('model.h5')
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    with open('config.pkl', 'rb') as f:
        config_data = pickle.load(f)
    return model, tokenizer, config_data

def predict_answer(question, model, tokenizer, idx_to_answer, max_len):
    """Predict answer for a given question."""
    seq = tokenizer.texts_to_sequences([question])
    padded = pad_sequences(seq, maxlen=max_len, padding='post', truncating='post')
    pred = model.predict(padded, verbose=0)
    idx = np.argmax(pred)
    confidence = float(np.max(pred))
    return idx_to_answer[idx], confidence

def get_confidence_class(conf):
    """Return CSS class based on confidence."""
    if conf >= 0.6:
        return "confidence-high"
    elif conf >= 0.3:
        return "confidence-medium"
    else:
        return "confidence-low"

def get_confidence_label(conf):
    """Return text label based on confidence."""
    if conf >= 0.6:
        return "High"
    elif conf >= 0.3:
        return "Medium"
    else:
        return "Low"

# Load artifacts
try:
    model, tokenizer, config_data = load_chatbot_artifacts()
    config = config_data['config']
    idx_to_answer = config_data['idx_to_answer']
    MAX_LEN = config['max_len']
    loaded = True
except Exception as e:
    st.error(f"Error loading model: {e}")
    loaded = False

# Sidebar
with st.sidebar:
    st.title("🏛️ Cambodia Guide")
    st.markdown("---")
    st.markdown("""
    <div class="sidebar-info">
    <b>About:</b><br>
    This AI chatbot uses a <b>SimpleRNN</b> model
to answer tourism questions about Cambodia.
    <br><br>
    <b>Model Info:</b><br>
    • Architecture: SimpleRNN<br>
    • Framework: TensorFlow/Keras<br>
    • Max sequence length: {}<br>
    • Total answers: {}
    <br><br>
    <b>Sample Questions:</b><br>
    • Where is Angkor Wat?<br>
    • What food should I try?<br>
    • Is Cambodia safe?<br>
    • Best time to visit?<br>
    • How to travel in Phnom Penh?
    </div>
    """.format(config.get('max_len', 'N/A') if loaded else 'N/A', 
               config.get('num_classes', 'N/A') if loaded else 'N/A'), 
    unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("💡 **Tip:** The chatbot works best with questions similar to its training data.")

    if st.button("🗑️ Clear All Conversations"):
        st.session_state.conversations = []
        st.session_state.current_conv_id = 0
        st.rerun()

# Initialize session state
if 'conversations' not in st.session_state:
    st.session_state.conversations = [{
        'id': 0,
        'title': 'Conversation 1',
        'messages': []
    }]
    st.session_state.current_conv_id = 0

# Main header
st.title("🇰🇭 Cambodia Tourism Chatbot")
st.caption("Powered by SimpleRNN | Ask me anything about traveling in Cambodia!")
st.markdown("---")

# Conversation tabs
conv_titles = [c['title'] for c in st.session_state.conversations]
col1, col2 = st.columns([4, 1])

with col1:
    selected_conv = st.selectbox(
        "Select Conversation:",
        range(len(conv_titles)),
        format_func=lambda i: conv_titles[i],
        index=st.session_state.current_conv_id
    )
    st.session_state.current_conv_id = selected_conv

with col2:
    if st.button("➕ New Chat"):
        new_id = len(st.session_state.conversations)
        st.session_state.conversations.append({
            'id': new_id,
            'title': f'Conversation {new_id + 1}',
            'messages': []
        })
        st.session_state.current_conv_id = new_id
        st.rerun()

current_conv = st.session_state.conversations[st.session_state.current_conv_id]

# Display chat messages
st.markdown("<div style='height: 400px; overflow-y: auto; padding: 10px; border: 1px solid #ddd; border-radius: 10px; background-color: #fafafa;'>", unsafe_allow_html=True)

if not current_conv['messages']:
    st.markdown("""
    <div style="text-align: center; color: #888; padding-top: 150px;">
        <h3>👋 Welcome!</h3>
        <p>Ask me about Angkor Wat, Cambodian food, safety, transport, visas, and more!</p>
    </div>
    """, unsafe_allow_html=True)

for msg in current_conv['messages']:
    if msg['role'] == 'user':
        st.markdown(f"""
        <div class="user-msg">
            <b>🧑 You:</b><br>{msg['content']}
        </div>
        """, unsafe_allow_html=True)
    else:
        conf_class = get_confidence_class(msg.get('confidence', 0))
        conf_label = get_confidence_label(msg.get('confidence', 0))
        st.markdown(f"""
        <div class="bot-msg">
            <b>🤖 Bot:</b><br>{msg['content']}<br><br>
            <span style="font-size: 0.8em; color: #666;">
                Confidence: <span class="{conf_class}">{conf_label} ({msg.get('confidence', 0):.2%})</span>
            </span>
        </div>
        """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

# Input area
st.markdown("---")
with st.form(key=f"chat_form_{current_conv['id']}", clear_on_submit=True):
    cols = st.columns([5, 1])
    with cols[0]:
        user_input = st.text_input(
            "Your question:",
            placeholder="e.g., Where is Angkor Wat?",
            label_visibility="collapsed"
        )
    with cols[1]:
        submit = st.form_submit_button("🚀 Send", use_container_width=True)

if submit and user_input.strip():
    if not loaded:
        st.error("Model not loaded. Please check if model files exist.")
    else:
        # Add user message
        current_conv['messages'].append({
            'role': 'user',
            'content': user_input.strip()
        })

        # Get prediction
        answer, confidence = predict_answer(
            user_input.strip(), model, tokenizer, idx_to_answer, MAX_LEN
        )

        # Add bot message
        current_conv['messages'].append({
            'role': 'bot',
            'content': answer,
            'confidence': confidence
        })

        # Update conversation title based on first message
        if len(current_conv['messages']) == 2:
            current_conv['title'] = user_input.strip()[:30] + "..." if len(user_input.strip()) > 30 else user_input.strip()

        st.rerun()

# Footer
st.markdown("---")
st.caption("📝 Note: This chatbot uses a SimpleRNN trained on limited data. It may fail on paraphrased or out-of-domain questions.")
