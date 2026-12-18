from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

prompt = PromptTemplate(
    template = "Generate a joke on {topic}",
    input_variables = ["topic"]
)

def word_count(text):
    return len(text.split())

parser = StrOutputParser()

joke_generator = RunnableSequence(prompt, model, parser)

parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "word_count": RunnableLambda(word_count)
})

final_chain = RunnableSequence(joke_generator, parallel_chain)

result = final_chain.invoke({"topic": "school"})
print(result["joke"], "\n", result["word_count"])


