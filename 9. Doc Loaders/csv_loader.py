from langchain_groq import ChatGroq
from dotenv import load_dotenv                 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import CSVLoader  

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")    

prompt = PromptTemplate(
    template = "Summarize the following CSV content: {text}",               
    input_variables = ["text"]
)   

parser = StrOutputParser()  

loader = CSVLoader(path="path/to/your/csv/file.csv")

#CSVLoader is a document loader in LangChain that is specifically designed to load CSV (Comma-Separated Values) files.
# It can handle CSV files (.csv) and extract the content for further processing.
# Each row in the CSV file is treated as a separate document, allowing you to work with structured data in your applications.

docs = loader.load()

print(len(docs))  # Print the number of documents loaded from the CSV file  