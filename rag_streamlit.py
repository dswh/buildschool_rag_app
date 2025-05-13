import os
import streamlit as st
import re
from dotenv import load_dotenv
from langchain.document_loaders import PyPDFLoader
from langchain_community.document_loaders import YoutubeLoader
from langchain.chat_models import init_chat_model
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate
)


load_dotenv()

## initialise the chat history
if 'history' not in st.session_state:
    st.session_state.history = []


st.set_page_config(page_title="My RAG", layout= "wide")
st.title("🤖 Chat with your docs!")


def is_valid_youtube_url(url: str) -> bool:
    """
    Validates if the given URL is a valid YouTube video URL.
    
    Args:
        url (str): The URL to validate
        
    Returns:
        bool: True if valid YouTube video URL, False otherwise
    """
    if not url:
        return False
        
    # Regular expression pattern for YouTube URLs
    youtube_regex = (
        r'(https?://)?(www\.)?(youtube|youtu|youtube-nocookie)\.(com|be)/'
        r'(watch\?v=|embed/|v/|.+\?v=)?([^&=%\?]{11})'
    )
    
    match = re.match(youtube_regex, url)
    return bool(match)


st.sidebar.header("📥 Source Input")
youtube_url = st.sidebar.text_input("▶️ YouTube URL")
pdf_file = st.sidebar.file_uploader("📄 Upload PDF", type=["pdf"])


def valid_source():
    return bool(youtube_url) or (pdf_file is not None)


# Render chat history
for user_msg, bot_msg in st.session_state.history:
    st.chat_message("user", avatar="🙋‍♂️").markdown(user_msg)
    st.chat_message("assistant", avatar="🤖").markdown(bot_msg)



# user input
user_input = st.chat_input("Ask a question...")


if user_input:
    if not valid_source():
        st.error("❌ Please provide at least one source!!!")
    else:
        with st.spinner("Generating answer ⌛️"):
            loaders = []
            if pdf_file:
                for 
                    pdf_path = os.path.join("./", pdf_file.name)
                    with open(pdf_path, "wb") as f:
                        f.write(pdf_file.getbuffer())
                    loaders.append(PyPDFLoader(pdf_path))
            if youtube_url:
                if is_valid_youtube_url(youtube_url):
                    loaders.append(
                        YoutubeLoader.from_youtube_url(youtube_url,
                                                       add_video_info=False)
                    )
                else:
                    st.error("❌ Invalid youtube url")
                    st.stop()

            docs = []
            for loader in loaders:
                docs.extend(loader.load())

            ## split the documents
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=150,
                separators=["\n\n", "\n", ".", " "]
            )
            splits = text_splitter.split_documents(docs)

            # embedding and vector store
            embedding = OpenAIEmbeddings(
                model="text-embedding-3-large",
                api_key=os.getenv("OPENAI_API_KEY")
            )

            db = FAISS.from_documents(splits, embedding)

            ## initialise LLM
            llm = init_chat_model(
                "gpt-4.1-mini",
                model_provider="openai",
                api_key=os.getenv("OPENAI_API_KEY")
            )

            ## build custom prompt template

            system_text = (
                "You are a context-aware assistant. "
                "Use the provided documents to answer user queries. "
                "If the answer is not in the docs, say you don't know."
            )

            condensed_template = ChatPromptTemplate.from_messages([
                SystemMessagePromptTemplate.from_template(system_text),
                HumanMessagePromptTemplate.from_template(
                    "Given the conversation and question, rephrase the question if needed for clarity.\n"
                    "Conversation: {chat_history}\nQuestion: {question}"
                )
            ])

            qa_template = ChatPromptTemplate.from_messages([
                SystemMessagePromptTemplate.from_template(system_text),
                HumanMessagePromptTemplate.from_template(
                    "Context: {context}\nConversation: {chat_history}\nQuestion: {question}"
                )
            ])



            qa_chain = ConversationalRetrievalChain.from_llm(
                llm,
                retriever = db.as_retriever(),
                condense_question_prompt=condensed_template,
                combine_docs_chain_kwargs={"prompt": qa_template},
                return_source_documents=False
            )

            result = qa_chain({
                "question": user_input,
                "chat_history": st.session_state.history
            })
            answer = result.get("answer")
    
        st.session_state.history.append((user_input, answer))
        st.chat_message("user", avatar="🙋‍♂️").markdown(user_input)
        st.chat_message("assistant", avatar="🤖").markdown(answer)
