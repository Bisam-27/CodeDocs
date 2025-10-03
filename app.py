import streamlit as st
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Layer, Dense
from tensorflow.keras.utils import register_keras_serializable
import kagglehub
import os

# Custom Attention Layer - EXACTLY as in training code
@register_keras_serializable(package="Custom", name="BahdanauAttention")
class BahdanauAttention(Layer):
    def __init__(self, units, name="bahdanau_attention", **kwargs):
        super().__init__(name=name, **kwargs)
        self.units = units
        self.W1 = Dense(units, name="W1")
        self.W2 = Dense(units, name="W2")
        self.V = Dense(1, name="V")

    def call(self, inputs, mask=None):
        query, values = inputs
        query_with_time_axis = tf.expand_dims(query, 2)
        score = self.V(tf.nn.tanh(
            self.W1(query_with_time_axis) + self.W2(values)[:, tf.newaxis, :, :]
        ))
        
        if mask is not None:
            score = tf.where(tf.expand_dims(tf.expand_dims(mask, 1), -1), score, -1e9)
        
        attention_weights = tf.nn.softmax(score, axis=2)
        context_vector = tf.reduce_sum(attention_weights * values[:, tf.newaxis, :, :], axis=2)
        return context_vector

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config

def load_css():
    with open('style.css') as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

@st.cache_resource
def load_models():
    path = kagglehub.dataset_download("nadeemahmad003/model-data")
    
    with open(os.path.join(path, 'code_tokenizer.pkl'), 'rb') as f:
        code_tokenizer = pickle.load(f)
    with open(os.path.join(path, 'summary_tokenizer.pkl'), 'rb') as f:
        summary_tokenizer = pickle.load(f)
    
    custom_objects = {'BahdanauAttention': BahdanauAttention}
    encoder = load_model(os.path.join(path, 'encoder_model.keras'), custom_objects=custom_objects, compile=False)
    decoder = load_model(os.path.join(path, 'decoder_model.keras'), custom_objects=custom_objects, compile=False)
    
    return code_tokenizer, summary_tokenizer, encoder, decoder

MAX_CODE_LEN = 300
MAX_SUMMARY_LEN = 80

def generate_summary(code, code_tok, summary_tok, enc, dec):
    seq = code_tok.texts_to_sequences([code])
    padded = pad_sequences(seq, maxlen=MAX_CODE_LEN, padding='post')
    
    # Encoder returns: [encoder_outputs, state_h, state_c, mask]
    e_out, e_h, e_c, e_mask = enc.predict(padded, verbose=0)
    
    # Initialize with <start> token (with angle brackets!)
    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = summary_tok.word_index['<start>']
    
    decoded_sentence = ''
    states = [e_h, e_c]
    
    for _ in range(MAX_SUMMARY_LEN):
        # Decoder expects: [input_token, encoder_outputs, mask, state_h, state_c]
        output_tokens, h, c = dec.predict(
            [target_seq, e_out, e_mask] + states, 
            verbose=0
        )
        
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_token = summary_tok.index_word.get(sampled_token_index, '')
        
        # Check for <end> token (with angle brackets!)
        if sampled_token == '<end>':
            break
        
        decoded_sentence += ' ' + sampled_token
        target_seq[0, 0] = sampled_token_index
        states = [h, c]
    
    return decoded_sentence.strip()

# UI Setup
st.set_page_config(page_title="Code Summarizer AI", page_icon="🚀", layout="wide")
load_css()

st.markdown('''
<div class="hero">
    <h1>🚀 Code Summarizer AI</h1>
    <p>Transform your Python code into concise summaries</p>
</div>
''', unsafe_allow_html=True)

with st.spinner('🔄 Loading AI models from Kaggle...'):
    code_tok, summary_tok, encoder, decoder = load_models()

st.success("✅ Models loaded successfully!")

st.markdown('<div class="container">', unsafe_allow_html=True)

code_input = st.text_area(
    "📝 Paste your Python code here",
    height=300,
    placeholder="def example_function(x, y):\n    '''Add two numbers'''\n    return x + y"
)

# Example code section
with st.expander("📖 Try Example Code"):
    example_code = """def add_numbers(a, b):
    '''Add two numbers together'''
    return a + b"""
    st.code(example_code, language="python")
    if st.button("Use This Example"):
        code_input = example_code
        st.rerun()

col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    if st.button("✨ Generate Summary", type="primary", use_container_width=True):
        if code_input.strip():
            with st.spinner('🤖 Analyzing code...'):
                try:
                    summary = generate_summary(code_input, code_tok, summary_tok, encoder, decoder)
                    
                    # Display result
                    if summary and "could not generate" not in summary.lower():
                        st.markdown(f'<div class="result"><h3>📝 Summary</h3><p>{summary}</p></div>', unsafe_allow_html=True)
                    else:
                        st.warning("⚠️ Model generated empty output. The model works best with Python functions similar to its training data.")
                        st.info("💡 Try a simple function with parameters and a clear purpose.")
                        
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        else:
            st.warning("⚠️ Please enter some code first!")

st.markdown('</div>', unsafe_allow_html=True)

st.markdown('''
<div class="footer">
    <p>Powered by Seq2Seq + Attention | Built with Streamlit</p>
</div>
''', unsafe_allow_html=True)
