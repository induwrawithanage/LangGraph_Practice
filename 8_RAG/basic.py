from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings  # Replace OpenAIEmbeddings with HuggingFaceEmbeddings (open-source alternative)
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq  # Import ChatGroq for Groq's LLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os # Import os module to set environment variable

load_dotenv()

# Load the GROQ_API_KEY from Colab's secrets and set it as an environment variable

# from google.colab import userdata
os.environ["GROQ_API_KEY"] = userdata.get('GROQ_API_KEY') # Removed the second argument (default value)

# Initialize embeddings using HuggingFace (e.g., sentence-transformers/all-MiniLM-L6-v2 for a lightweight, effective model)
# You can swap the model_name to other HF models like "sentence-transformers/all-mpnet-base-v2" for better quality
embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

docs = [
    Document(
        page_content="Peak Performance Gym was founded in 2015 by former Olympic athlete Marcus Chen. With over 15 years of experience in professional athletics, Marcus established the gym to provide personalized fitness solutions for people of all levels. The gym spans 10,000 square feet and features state-of-the-art equipment.",
        metadata={"source": "about.txt"}
    ),
    Document(
        page_content="Peak Performance Gym is open Monday through Friday from 5:00 AM to 11:00 PM. On weekends, our hours are 7:00 AM to 9:00 PM. We remain closed on major national holidays. Members with Premium access can enter using their key cards 24/7, including holidays.",
        metadata={"source": "hours.txt"}
    ),
    Document(
        page_content="Our membership plans include: Basic (₹1,500/month) with access to gym floor and basic equipment; Standard (₹2,500/month) adds group classes and locker facilities; Premium (₹4,000/month) includes 24/7 access, personal training sessions, and spa facilities. We offer student and senior citizen discounts of 15% on all plans. Corporate partnerships are available for companies with 10+ employees joining.",
        metadata={"source": "membership.txt"}
    ),
    Document(
        page_content="Group fitness classes at Peak Performance Gym include Yoga (beginner, intermediate, advanced), HIIT, Zumba, Spin Cycling, CrossFit, and Pilates. Beginner classes are held every Monday and Wednesday at 6:00 PM. Intermediate and advanced classes are scheduled throughout the week. The full schedule is available on our mobile app or at the reception desk.",
        metadata={"source": "classes.txt"}
    ),
    Document(
        page_content="Personal trainers at Peak Performance Gym are all certified professionals with minimum 5 years of experience. Each new member receives a complimentary fitness assessment and one free session with a trainer. Our head trainer, Neha Kapoor, specializes in rehabilitation fitness and sports-specific training. Personal training sessions can be booked individually (₹800/session) or in packages of 10 (₹7,000) or 20 (₹₹13,000).",
        metadata={"source": "trainers.txt"}
    ),
    Document(
        page_content="Peak Performance Gym's facilities include a cardio zone with 30+ machines, strength training area, functional fitness space, dedicated yoga studio, spin class room, swimming pool (25m), sauna and steam rooms, juice bar, and locker rooms with shower facilities. Our equipment is replaced or upgraded every 3 years to ensure members have access to the latest fitness technology.",
        metadata={"source": "facilities.txt"}
    )
]

# Create the Chroma vector store (works seamlessly with HF embeddings)
db = Chroma.from_documents(docs, embedding_function)

retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": 3})

# Test retrieval (unchanged)
retriever.invoke("Who founded the gym and what are the timings?")

# Prompt template (unchanged)
template = """
Answer the question based only on the following context: {context}
Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

# Initialize Groq LLM (replace ChatOpenAI with ChatGroq)
# Set your GROQ_API_KEY environment variable before running
llm = ChatGroq(model="llama-3.1-8b-instant")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# RAG chain (updated to use Groq LLM)
qa_chain = (
    {
        "context": lambda x: format_docs(retriever.invoke(x)),
        "question": lambda x: x
    }
    | prompt
    | llm
    | StrOutputParser()
)

# Test the chain (unchanged)
qa_chain.invoke("Who is the owner and what are the timings?")