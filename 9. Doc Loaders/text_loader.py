#TextLoader is a document loader in LangChain that is specifically designed to load text documents. 
# It can handle various text formats, such as plain text files (.txt), and extract the content for further processing. 
# The TextLoader provides a simple interface to read and load text data, making it easy to work with textual information 
# in your applications.

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

prompt = PromptTemplate(
    template = "Summarize the following text: {text}",
    input_variables = ["text"]
)

parser = StrOutputParser()


loader = TextLoader("poem.txt", encoding="utf-8")

docs = loader.load()    

chain = prompt| model | parser

result = chain.invoke({"text": docs[0].page_content})

print(result)