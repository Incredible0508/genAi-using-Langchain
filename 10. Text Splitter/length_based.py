from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

prompt = PromptTemplate(
    template = "Summarize the following PDF content: {text}",
    input_variables = ["text"]
)
parser = StrOutputParser()      

loader = TextLoader("asia.txt")   

splitter = CharacterTextSplitter(chunk_size=100, 
                                    chunk_overlap=10,
                                    separator=""
            )


docs = loader.load()

split_docs = splitter.split_documents(docs)

print(split_docs[0].page_content)  # Print the content of the first split document