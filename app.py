import streamlit as st
import inference as ai_model # This imports the logic from Phase 3
import time

# --- Configuration ---
st.set_page_config(
    page_title="AI Recipe Generator",
    page_icon="🍲",
    layout="centered"
)

def main():
    st.title("🍲 AI Recipe Generator")
    st.markdown("Enter the desired **Recipe Name** and a list of **Ingredients** (separated by commas) to generate cooking instructions.")
    
    # Check if the model loaded successfully (checks for H5 file)
    if ai_model.INFERENCE_ENCODER_MODEL is None:
        st.error("Error: AI Model Assets Not Found.")
        st.warning("Please ensure training is complete and 'recipe_generator_model.h5', 'tokenizer.pkl', and 'model_params.pkl' exist in the root folder.")
        return

    # --- User Input ---
    recipe_name = st.text_input("Recipe Name (e.g., 'Spicy Chicken Curry'):", "")
    ingredients = st.text_area("Ingredients (e.g., 'chicken, curry powder, onion, tomato, yogurt'):", "")
    
    # --- Generate Button ---
    if st.button("Generate Instructions", type="primary"):
        if not recipe_name or not ingredients:
            st.error("Please enter both a Recipe Name and Ingredients.")
            return

        # Combine input in the format the model was trained on
        input_text = f"{recipe_name} | {ingredients}"
        
        with st.spinner('AI is generating instructions...'):
            start_time = time.time()
            
            # Call the generation function from inference.py (Phase 3)
            generated_instructions = ai_model.generate_recipe_instructions(input_text)
            
            end_time = time.time()
            generation_time = end_time - start_time
        
        # --- Display Results ---
        st.subheader("Generated Instructions")
        
        # Simple formatting cleanup
        formatted_instructions = generated_instructions.replace(' .', '.').replace(' ,', ',').strip()
        
        # Format the instructions for display
        if formatted_instructions.startswith('step 1:'):
            st.info(formatted_instructions.replace(' step', '\n\n**Step'))
        else:
            st.success(formatted_instructions)
            
        st.caption(f"Generation took {generation_time:.2f} seconds.")


if __name__ == '__main__':
    main()