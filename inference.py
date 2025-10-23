import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Embedding, GRU, Dense, Input
from tensorflow.keras.utils import custom_object_scope
from tensorflow.keras.layers import Layer # New import for custom layer definition

# -----------------------------------------------------------------------
# --- CRITICAL FIX: DEFINE THE MISSING LAYER AS A CLASS ---
# This is the last resort fix for serialization issues where Keras expects 
# a registered class instead of a lambda function.
class NotEqual(Layer):
    """Placeholder class for the missing 'NotEqual' layer."""
    def __init__(self, **kwargs):
        super(NotEqual, self).__init__(**kwargs)
    
    # This is required for Keras to recognize how to recreate the object
    def get_config(self):
        return super(NotEqual, self).get_config()
    
    # We do NOT define the 'call' method because we only need the class 
    # to satisfy the model loading process. The actual logic is not needed 
    # since we are loading weights into a rebuilt architecture.

# -----------------------------------------------------------------------

# --- Load Assets (Run once at startup) ---
try:
    with open('model_params.pkl', 'rb') as f:
        params = pickle.load(f)
    
    # Extract necessary parameters
    MAX_OUTPUT_LENGTH = params.get('max_output_length', 50)
    WORD_TO_INDEX = params.get('word_index', {})
    INDEX_TO_WORD = params.get('index_word', {})
    VOCAB_SIZE = params.get('vocab_size', 10000)
    MAX_INPUT_LENGTH = params.get('max_input_length', 50)
    HIDDEN_UNITS = 512 # Retaining the assumed default

    # --- STEP A: RECREATE ARCHITECTURE ---
    # YOU MUST ENSURE THIS BLOCK MATCHES YOUR TRAINING ARCHITECTURE EXACTLY!
    
    # Encoder Architecture
    encoder_inputs = Input(shape=(MAX_INPUT_LENGTH,), name='encoder_input')
    encoder_embedding = Embedding(VOCAB_SIZE, HIDDEN_UNITS, name='encoder_embedding')(encoder_inputs)
    encoder_gru, encoder_state = GRU(HIDDEN_UNITS, return_state=True, name='encoder_gru')(encoder_embedding)

    # Decoder Architecture
    decoder_inputs = Input(shape=(MAX_OUTPUT_LENGTH,), name='decoder_input') 
    decoder_embedding = Embedding(VOCAB_SIZE, HIDDEN_UNITS, name='decoder_embedding')(decoder_inputs)
    decoder_gru = GRU(HIDDEN_UNITS, return_sequences=True, return_state=True, name='decoder_gru')
    decoder_outputs, _ = decoder_gru(decoder_embedding, initial_state=encoder_state)
    decoder_dense = Dense(VOCAB_SIZE, activation='softmax', name='decoder_output')
    decoder_outputs = decoder_dense(decoder_outputs)

    # Final Full Model
    full_model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
    
    # --- STEP B: LOAD WEIGHTS ONLY WITH THE CUSTOM OBJECT ---
    # We define custom objects including our new NotEqual class
    custom_objects = {'NotEqual': NotEqual}
    
    # Use custom_object_scope and load_weights
    with custom_object_scope(custom_objects):
        # We still use load_weights because it is safer than load_model, 
        # but we need the custom object scope for the weights file's layer names.
        full_model.load_weights('recipe_generator_model.h5', by_name=True)
    
    # --- STEP C: Reconstruct Inference Models (The rest of your code) ---
    
    # The Encoder model
    INFERENCE_ENCODER_MODEL = tf.keras.models.Model(encoder_inputs, encoder_state)

    # The Decoder model 
    decoder_input = full_model.input[1]
    decoder_state_input = tf.keras.layers.Input(shape=(HIDDEN_UNITS,), name='decoder_state_input') 
    
    decoder_embedding_layer = full_model.get_layer('decoder_embedding')
    decoder_gru_layer = full_model.get_layer('decoder_gru')
    decoder_dense_layer = full_model.get_layer('decoder_output')
    
    decoder_embedding_output = decoder_embedding_layer(decoder_input)
    decoder_output_gru, decoder_state_output = decoder_gru_layer(
        decoder_embedding_output, initial_state=decoder_state_input
    )
    
    decoder_output = decoder_dense_layer(decoder_output_gru)

    INFERENCE_DECODER_MODEL = tf.keras.models.Model(
        [decoder_input] + [decoder_state_input],
        [decoder_output] + [decoder_state_output]
    )

    print("Inference models loaded successfully by loading weights with custom class definition.")

except Exception as e:
    print(f"Error loading models or parameters in inference.py: {e}")
    INFERENCE_ENCODER_MODEL = None
    INFERENCE_DECODER_MODEL = None
    INDEX_TO_WORD = {}
    WORD_TO_INDEX = {}
    MAX_INPUT_LENGTH = 50
    MAX_OUTPUT_LENGTH = 50


# --- The Main Generation Function (Remains the same) ---
def generate_recipe_instructions(input_text):
    if INFERENCE_ENCODER_MODEL is None or INFERENCE_DECODER_MODEL is None:
        return "Model not loaded. Please ensure training is complete and 'recipe_generator_model.h5' exists."

    # 1. Preprocess Input
    input_seq = [WORD_TO_INDEX.get(word, 0) for word in tf.keras.preprocessing.text.text_to_word_sequence(input_text)]
    encoder_input_data = pad_sequences([input_seq], maxlen=MAX_INPUT_LENGTH, padding='post')
    
    # 2. Encode the Input (Get the context state)
    states_value = INFERENCE_ENCODER_MODEL.predict(encoder_input_data)
    
    # 3. Prepare the Decoder Start
    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = WORD_TO_INDEX.get('<start>', 0)
    
    # 4. Generation Loop
    generated_instructions = ''
    
    for _ in range(MAX_OUTPUT_LENGTH):
        # Predict the next word and the new state
        output_tokens, h = INFERENCE_DECODER_MODEL.predict([target_seq] + [states_value])
        
        # Get the index of the predicted word
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        
        # Look up the word
        sampled_word = INDEX_TO_WORD.get(sampled_token_index, '')
        
        # Exit if the end token is generated
        if (sampled_word == '<end>'):
            break
            
        generated_instructions += ' ' + sampled_word
        
        # Update the target sequence and state
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = sampled_token_index
        states_value = h
    
    # Final cleanup
    instructions = generated_instructions.strip()
    return instructions