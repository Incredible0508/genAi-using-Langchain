#WebBase Loader is a specialized document loader designed to fetch and process web-based content. 
# It can handle various web formats, including HTML, JSON, and XML, making it versatile for different 
# web scraping and data extraction tasks.

#It uses BeautifulSoup to parse HTML content and extract relevant information from web pages.

#When to use? For example, if you want to extract product information from an e-commerce website, 
# you can use the WebBaseLoader to fetch the HTML content of the product page and then parse it to extract 
# details such as product name, price, description, and reviews.

#Limitations: WebBaseLoader is primarily designed for web-based content and may not be suitable for loading 
# documents from local files or other sources.


from langchain_community.document_loaders import WebBaseLoader      
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser

load_dotenv()   

model = ChatGroq(model="openai/gpt-oss-20b")    

prompt = PromptTemplate(
    template = "What is the cheaptest possible price for this product: {text}",
    input_variables = ["text"]
)
parser = StrOutputParser()


url = "https://www.flipkart.com/yagnik-fashion-women-kurta-pant-dupatta-set/p/itm63589a4ab860f?pid=ETHHQYRZZNT2FKKA&lid=LSTETHHQYRZZNT2FKKAEFTOLM&hl_lid=&marketplace=FLIPKART&fm=eyJ3dHAiOiJwbXVfdjMiLCJwcnB0IjoiaHAiLCJtaWQiOiJjb250aW51dW0vaHAifQ%3D%3D&ctx=eyJkZWxpdmVyZWRCeSI6IiIsImRpc3BsYXlQcmljZSI6IjY5MSJ9&pageUID=1797683256791"
loader = WebBaseLoader(web_path=url)

docs = loader.load()

chain = prompt | model | parser

result = chain_result = chain.invoke({"text": docs[0].page_content})

print(result)