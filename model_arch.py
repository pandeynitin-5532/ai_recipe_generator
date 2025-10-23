import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, GRU, Dense, Concatenate

# --- 1. Load Data and Parameters ---
def load_assets():
    print("Loading processed data and model parameters...")
    # Load parameters (like vocab size and sequence lengths)
    try:
        with open('model_params.pkl', 'rb') as f:
            params = pickle.load(f)
        
        # Load the numerical data
        data = np.load('processed_data.npz')
        
        return data['encoder_input'], data['decoder_input'], data['decoder_target'], params
    except FileNotFoundError:
        print("Error: Required files (model_params.pkl or processed_data.npz) not found.")
        print("Please run 'python data_prep.py' first.")
        return None, None, None, None

# --- 2. Define the Sequence-to-Sequence Model ---
def build_model(vocab_size, max_input_length, max_output_length):
    # --- Configuration ---
    EMBEDDING_DIM = 256
    HIDDEN_UNITS = 512
    
    # -------------------
    # --- ENCODER MODEL ---
    # -------------------
    # Input takes the recipe/ingredient sequence
    encoder_inputs = Input(shape=(max_input_length,), name='encoder_input')
    
    # Embedding layer converts integer sequences to dense vectors
    encoder_embedding = Embedding(vocab_size, EMBEDDING_DIM, name='encoder_embedding', mask_zero=True)(encoder_inputs)
    
    # GRU layer processes the sequence and captures the 'context' (state)
    _, state_h = GRU(HIDDEN_UNITS, return_state=True, name='encoder_gru')(encoder_embedding)
    
    # The Encoder model only outputs the context state
    encoder_model = Model(encoder_inputs, state_h, name='Encoder')
    
    # -------------------
    # --- DECODER MODEL ---
    # -------------------
    # 1. Decoder input takes the shifted target sequence (<start> word, word 1, word 2, ...)
    decoder_inputs = Input(shape=(max_output_length,), name='decoder_input')
    
    # 2. Embedding layer for the decoder
    decoder_embedding = Embedding(vocab_size, EMBEDDING_DIM, name='decoder_embedding', mask_zero=True)(decoder_inputs)
    
    # 3. GRU layer, initialized with the Encoder's final state (context)
    decoder_gru = GRU(HIDDEN_UNITS, return_sequences=True, return_state=True, name='decoder_gru')
    decoder_outputs, _ = decoder_gru(decoder_embedding, initial_state=state_h)
    
    # 4. Dense layer to map GRU output back to the size of the vocabulary
    decoder_dense = Dense(vocab_size, activation='softmax', name='decoder_output')
    decoder_outputs = decoder_dense(decoder_outputs)
    
    # -------------------
    # --- FULL TRAINING MODEL ---
    # -------------------
    # Combines Encoder and Decoder for training
    model = Model([encoder_inputs, decoder_inputs], decoder_outputs, name='Recipe_Generator_Seq2Seq')
    
    return model, encoder_model, decoder_gru, decoder_dense


if __name__ == '__main__':
    enc_in, dec_in, dec_target, params = load_assets()
    
    if enc_in is not None:
        vocab_size = params['vocab_size']
        max_in_len = params['max_input_length']
        max_out_len = params['max_output_length']
        
        # Build the model
        model, _, _, _ = build_model(vocab_size, max_in_len, max_out_len)
        
        # Compile the model
        model.compile(optimizer='adam', 
                      loss='sparse_categorical_crossentropy', 
                      metrics=['accuracy'])
        
        print("\n--- Model Summary ---")
        model.summary()

        # --- 3. Train the Model ---
        print("\n--- Starting Training (This will take a few hours) ---")
        # Training arguments
        EPOCHS = 10 
        BATCH_SIZE = 64
        
        # Keras expects 3D output for target when using sparse_categorical_crossentropy, 
        # so we use the prepared 3D target data from data_prep.py
        model.fit([enc_in, dec_in], 
                  dec_target, 
                  batch_size=BATCH_SIZE, 
                  epochs=EPOCHS, 
                  validation_split=0.1)
        
        # --- 4. Save Your Work ---
        model.save('recipe_generator_model.h5')
        print("\nModel trained and saved as 'recipe_generator_model.h5'")