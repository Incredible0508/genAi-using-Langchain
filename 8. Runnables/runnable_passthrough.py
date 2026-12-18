from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

prompt1 = PromptTemplate(
    template = "Generate a joke on {topic}",
    input_variables = ["topic"]
)

prompt2 = PromptTemplate(
    template = "Explain the following {joke}",
    input_variables = ["joke"]
)   

parser = StrOutputParser()

joke_generator = RunnableSequence(prompt1, model, parser)

parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "explanation": RunnableSequence(prompt2, model, parser)
})

final_chain = RunnableSequence(joke_generator, parallel_chain)

result = final_chain.invoke({"topic": "school"})
print(result)