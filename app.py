import os
from flask import Flask, render_template, request
from dotenv import load_dotenv
from groq import Groq
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS

app = Flask(__name__)
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ✅ Filter to convert \n into <br>
@app.template_filter('nl2br')
def nl2br(value):
    return value.replace("\n", "\n") if value else value

embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = FAISS.load_local(
    "faiss_index",
    embeddings=embedding_function,
    allow_dangerous_deserialization=True
)
retriever = vector_store.as_retriever(search_kwargs={'k': 4})

chat_history = []

def generate_rag_answer(question, context):
    system_prompt = """
    You are a helpful assistant answering questions about "The Art of War". 
    Answer the user's question based ONLY on the provided context and the conversation history.
    If the context does not contain the answer, state that you cannot answer from the given information.
    Do not use any of your outside knowledge.
    """
    messages = [{"role": "system", "content": system_prompt}]
    for author, text in chat_history:
        messages.append({"role": author, "content": text})

    user_prompt = f"Context: \"{context}\"\n\nQuestion: \"{question}\""
    messages.append({"role": "user", "content": user_prompt})

    try:
        chat_completion = client.chat.completions.create(
            messages=messages, model="llama3-8b-8192"
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        print(f"Exception occurred during Groq API call: {e}")
        return "Sorry, I encountered an error while generating the answer."

@app.route('/', methods=['POST', 'GET'])
def index():
    global chat_history
    last_question = None
    last_context = None

    if request.method == "POST":
        user_question = request.form['question']
        if user_question:
            history_str = "\n".join([f"{author.capitalize()}: {text}" for author, text in chat_history])

            conversational_query = f"{history_str}\n\nUser: {user_question}"
            relevant_docs = retriever.invoke(conversational_query)
            context = "\n\n".join([doc.page_content for doc in relevant_docs])

            answer = generate_rag_answer(user_question, context)

            chat_history.append(("user", user_question))
            chat_history.append(("assistant", answer))

            if len(chat_history) > 6:
                chat_history = chat_history[-6:]

            last_question = user_question
            last_context = context

    # ✅ Pass variables normally, use filter in HTML
    return render_template(
        "index.html", 
        chat_history=chat_history, 
        last_question=last_question, 
        last_context=last_context
    )

@app.route('/clear', methods=['POST'])
def clear_history():
    global chat_history
    chat_history = []
    return render_template(
        "index.html", 
        chat_history=chat_history, 
        last_question=None, 
        last_context=None
    )

if __name__ == '__main__':
    app.run(debug=True)
