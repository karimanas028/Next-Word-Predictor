import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model=load_model('next_word_model.h5')

with open('tokenizer.pkl', 'rb') as f:
    token= pickle.load(f)

reverse_index= {idx: word for word, idx in token.word_index.items()}

max_len=44

def generate_text(seed_text,num_words):
    text= seed_text
    for i in range(num_words):
        seq=token.texts_to_sequences([text])[0]
        padded= pad_sequences([seq],maxlen= max_len, padding = 'pre')
        prediction= model.predict(padded, verbose= 0)
        pos= np.argmax(prediction)
        next_word= reverse_index.get(pos, " ")
        text += " "+ next_word
    return text

st.title('Next Word Prediction')

seed= st.text_input('Enter a Starting Text: ', 'Hello')

num_words= st.slider('Number of words to generate', 1,20,10)

if st.button('Generate'):
    result= generate_text(seed, num_words)
    st.write(result)