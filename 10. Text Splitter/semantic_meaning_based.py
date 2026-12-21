from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_experimental.text_splitter import SemanticChunker

#note langchain_experimental.text_splitter is an experimental module and may not be stable for production use. 
# It doesnt work with langchain 1.0.0 and above, so you may need to downgrade to langchain 0.1.0 or below to use it.

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

parser = StrOutputParser()

text = """Apple is a fruit that grows on trees. It is typically red, green, or yellow in color and has a sweet taste. Apples are rich in vitamins and fiber, making them a healthy snack option.
Bananas are another popular fruit that is known for its yellow peel and soft, sweet flesh. They are a good source of potassium and can be eaten on their own or used in smoothies and desserts.
Oranges are citrus fruits that are known for their bright orange color and tangy flavor. They are high in vitamin C and can be eaten fresh or juiced for a refreshing drink.
Grapes are small, round fruits that grow in clusters on vines. They can be eaten fresh, dried as raisins, or used to make wine. Grapes come in various colors, including red, green, and purple, and are a good source of antioxidants.
Strawberries are red, heart-shaped fruits that are sweet and juicy. They are often eaten fresh, added to desserts, or used in
"""

