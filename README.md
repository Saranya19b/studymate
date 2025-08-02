# Studymate

Chat with your PDFs

This is a Streamlit application that lets you upload PDF files and ask questions about them using a powerful LLM (Mixtral 8x7B via Together API).

## Features

- Upload multiple PDFs
- Ask questions based on their content
- Uses HuggingFace embeddings and FAISS for retrieval
- Powered by Together AI LLM (Mixtral-8x7B)

## Setup Instructions

1. Create and activate a virtual environment:
   python3 -m venv venv
   source venv/bin/activate # On Windows use `venv\Scripts\activate`

2. Install requirements:
   pip install -r requirements.txt

3. Set up environment variables:

   - Create a `.env` file with the following content:
     HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
     TOGETHER_API_KEY=your_together_api_key

4. Run the app:
   streamlit run app.py

## Notes

- Uploaded PDFs are saved to the `pdfs/` folder.
- Only PDF format is supported.
- Ensure you do **not** commit the `venv/` folder. It is listed in `.gitignore`.

Happy chatting with your documents!
