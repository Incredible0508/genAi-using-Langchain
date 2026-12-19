#Directory Loader has been deprecated and is no longer available in the latest versions of LangChain. 
# Instead, you can use the TextLoader class to load text files from a directory. 
# The TextLoader provides a simple interface to read and load text data, making it easy to work with textual information in your applications.

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser       

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")    

prompt = PromptTemplate(
    template = "Summarize the following text: {text}",
    input_variables = ["text"]
)
parser = StrOutputParser()

loader = DirectoryLoader("path/to/your/directory", 
                         glob="**/*.txt", 
                         loader_cls=PyPDFLoader, 
                         loader_kwargs={"encoding": "utf-8"}
)

docs = loader.load()


#Lazy loading is a feature that allows you to load documents from a directory on-demand, rather than loading all documents at once.
#lazy_load() method is used to enable lazy loading in the DirectoryLoader. 
# When lazy loading is enabled, documents are loaded only when they are accessed, which can help reduce memory usage and improve performance 
# when working with large directories of documents. 
# It returns an iterator that yields documents one at a time, allowing you to process them as 
# needed without loading the entire directory into memory. while load() method loads all documents from the directory at once and returns a list of Document objects.

for doc in loader.lazy_load():
    chain = prompt | model | parser
    result = chain.invoke({"text": doc.page_content})
    print(result)