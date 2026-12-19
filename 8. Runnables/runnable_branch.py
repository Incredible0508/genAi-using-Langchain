from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda, RunnableBranch

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

prompt1 = PromptTemplate(
    template = "Generate a joke on {topic}",
    input_variables = ["topic"]
)

joke_generator = RunnableSequence(prompt1, model, StrOutputParser())

prompt2 = PromptTemplate(
    template = "compress the following: {joke}",
    input_variables = ["joke"]
)

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 15, RunnableSequence(prompt2, model, StrOutputParser())),
    RunnablePassthrough()
)

final_chain = RunnableSequence(joke_generator, branch_chain)

print(final_chain.invoke({"topic": "school"}))

