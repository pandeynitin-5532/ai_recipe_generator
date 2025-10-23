import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# --- CONFIGURATION ---
DATA_FILE = 'recipes.csv' # **REPLACE WITH YOUR FILE NAME IF DIFFERENT**
MAX_VOCAB_SIZE = 5000     # Limit the number of unique words the AI learns
MAX_SEQ_LENGTH = 50       # Max length of any input/output sequence

# --- 1. Load and Combine Data ---
def load_and_clean_data(file_path):
    print("Loading and cleaning data...")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found. Please ensure your recipe CSV is in the project folder.")
        return None, None
    
    # Simple cleaning: fill missing values, convert to string, lowercase
    df = df.fillna('')
    
    # Assume your columns are 'title', 'ingredients', and 'instructions'
    # Combine title and ingredients for the encoder input
    df['input_text'] = df['name'].astype(str) + " | " + df['ingredients'].astype(str)
    
    # Add start/end tokens to instructions for the decoder output
    df['target_text'] = '<start> ' + df['instructions'].astype(str) + ' <end>'
    
    # Get lists of input and target sentences
    input_sentences = df['input_text'].tolist()
    target_sentences = df['target_text'].tolist()
    
    return input_sentences, target_sentences

# --- 2. Tokenization and Sequence Creation ---
def tokenize_and_pad(input_sentences, target_sentences):
    # Create the Tokenizer
    # We fit the tokenizer on *all* text to create a unified vocabulary
    all_text = input_sentences + target_sentences
    tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE, filters='!"#$%&()*+,-./:;=?@[\\]^_`{|}~\t\n', lower=True)
    tokenizer.fit_on_texts(all_text)
    
    # Convert text to sequences of numbers
    encoder_input_sequences = tokenizer.texts_to_sequences(input_sentences)
    decoder_output_sequences = tokenizer.texts_to_sequences(target_sentences)
    
    # Determine the actual max length for padding
    max_input_length = MAX_SEQ_LENGTH
    max_output_length = MAX_SEQ_LENGTH

    # Padding: Make all sequences the same length (MAX_SEQ_LENGTH)
    encoder_input_data = pad_sequences(encoder_input_sequences, maxlen=max_input_length, padding='post')
    decoder_output_data = pad_sequences(decoder_output_sequences, maxlen=max_output_length, padding='post')
    
    # Prepare Decoder Input (Shifted Target) and Target Data
    # Decoder Target Data is the output sequence, shifted by one word
    decoder_target_data = np.zeros(decoder_output_data.shape)
    
    # Decoder input is the target shifted right (starts with <start> token)
    decoder_input_data = decoder_output_data
    
    # Decoder target is the target shifted left (ends with <end> token)
    # The target at time 't' is the word to predict at time 't'
    for i in range(decoder_output_data.shape[0]):
        for t in range(decoder_output_data.shape[1] - 1):
            decoder_target_data[i, t] = decoder_output_data[i, t + 1]
    
    # We only need the first 2D array for the target because Keras handles the 3D conversion internally
    decoder_target_data = np.expand_dims(decoder_target_data, axis=-1)

    return encoder_input_data, decoder_input_data, decoder_target_data, tokenizer, max_input_length, max_output_length

# --- 3. Save Assets ---
def save_assets(tokenizer, data, max_input_length, max_output_length):
    # Save the Tokenizer object for reuse in the Streamlit app
    with open('tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)

    # Save the processed data for training
    np.savez('processed_data.npz', 
             encoder_input=data[0], 
             decoder_input=data[1], 
             decoder_target=data[2])
    
    # Save parameters for model construction and inference
    with open('model_params.pkl', 'wb') as f:
        pickle.dump({
            'vocab_size': len(tokenizer.word_index) + 1,
            'max_input_length': max_input_length,
            'max_output_length': max_output_length,
            'word_index': tokenizer.word_index,
            'index_word': {v: k for k, v in tokenizer.word_index.items()}
        }, f)
    
    print("\n--- Data Preparation Complete! ---")
    print(f"Total samples processed: {data[0].shape[0]}")
    print(f"Vocabulary Size: {len(tokenizer.word_index) + 1}")
    print("Files created: tokenizer.pkl, processed_data.npz, model_params.pkl")


if __name__ == '__main__':
    input_s, target_s = load_and_clean_data(DATA_FILE)
    if input_s is not None:
        encoder_input, decoder_input, decoder_target, tokenizer, max_in_len, max_out_len = tokenize_and_pad(input_s, target_s)
        save_assets(tokenizer, (encoder_input, decoder_input, decoder_target), max_in_len, max_out_len)
        print("\nReady for Phase 2: Model Training!")