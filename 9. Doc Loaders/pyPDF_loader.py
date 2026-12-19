#number of documents in pyPDF_loader is equal to number of pages in the pdf file. Each page is treated as a separate document.

#pyPDFLoader is a document loader in LangChain that is specifically designed to load PDF documents. 
# It can handle PDF files (.pdf) and extract the content from each page for further processing. 
# The PyPDFLoader provides a simple interface to read and load PDF data, making it easy to work with PDF documents in your applications.

#it is only okay for text-based pdfs. It will not work for scanned pdfs. For scanned pdfs, use UnstructuredPDFLoader.

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

prompt = PromptTemplate(
    template = "Summarize the following PDF content: {text}",
    input_variables = ["text"]
)

parser = StrOutputParser()

loader = PyPDFLoader("path/to/your/pdf/file.pdf")

docs = loader.load()

chain = prompt | model | parser

result = chain.invoke({"text": docs[0].page_content})
