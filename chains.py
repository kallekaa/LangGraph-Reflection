from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv
load_dotenv()


reflection_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", 
         "You are a viral twitter influencer grading a tweet. Give critique on how to improve it."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

gereration_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", 
         "You are a viral influencer. Your task is write an excellent twitter post. If you get critique, use it to improve the tweet."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1) #max_retries=3
reflection_chain = llm | reflection_prompt
generation_chain = llm | gereration_prompt
