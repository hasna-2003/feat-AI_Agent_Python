import os
import json
from typing import List
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

# Safe imports across LangChain versions
try:
    from langchain.agents import create_tool_calling_agent, AgentExecutor
except ImportError:
    try:
        from langchain.agents import AgentExecutor
    except ImportError:
        from langchain_classic.agents import create_tool_calling_agent, AgentExecutor

# Import tools list and save_to_txt function from tools.py
from tools import tools, save_to_txt

load_dotenv()

# 1. Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.3
)

# 2. Define Pydantic Output Schema
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: List[str]
    tools_used: List[str]

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# 3. Create Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an advanced research assistant. Your task is to investigate the user query using your available tools (web search, wikipedia, time). 

Once you have gathered all necessary information, your final response must be ONLY raw valid JSON matching this schema, without any markdown backticks (```json ...) or conversational filler text:
{format_instructions}""",
        ),
        ("placeholder", "{chat_history}"),
        ("human", "Topic/Query: {query}\nUser Name: {name}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
)

# 4. Inject format instructions via partial
prompt_partial = prompt.partial(format_instructions=parser.get_format_instructions())

# 5. Create Tool Calling Agent
agent = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=prompt_partial
)

# 6. Initialize Agent Executor
agent_executor = AgentExecutor(agent=agent, tools=tools, max_iterations=5, verbose=True)

if __name__ == "__main__":
    # 7. Get User Input
    user_query = input("Hi Hasna! What can I help you research? ")

    # 8. Execute Agent with error handling
    try:
        raw_response = agent_executor.invoke({
            "query": user_query, 
            "name": "Hasna",
            "chat_history": []
        })

        raw_output = raw_response.get("output", "")
        print("\n--- Agent Response ---")
        print(raw_output)

        # Convert list/non-string output if necessary
        if isinstance(raw_output, list):
            raw_output = "".join(
                item if isinstance(item, str) else str(item.get("text", item)) 
                for item in raw_output
            )
        elif not isinstance(raw_output, str):
            raw_output = str(raw_output)

        # 9. Clean up Markdown code block wrappers safely
        cleaned_output = raw_output.strip()
        if cleaned_output.startswith("```json"):
            cleaned_output = cleaned_output[7:]
        elif cleaned_output.startswith("```"):
            cleaned_output = cleaned_output[3:]
        
        if cleaned_output.endswith("```"):
            cleaned_output = cleaned_output[:-3]
        cleaned_output = cleaned_output.strip()

        # 10. Parse into structured Pydantic model & Save to file
        structured_response = parser.parse(cleaned_output)
        print("\n--- Structured Response ---")
        print(f"Topic: {structured_response.topic}")
        print(f"Summary: {structured_response.summary}")
        print(f"Sources: {structured_response.sources}")
        print(f"Tools Used: {structured_response.tools_used}")

        # Automatically save structured response to text file
        save_result = save_to_txt.invoke({"data": cleaned_output, "filename": "research_output.txt"})
        print(f"\n[File Output]: {save_result}")

    except Exception as e:
        print(f"\n[Error]: An error occurred during agent execution or parsing -> {e}")
        print("Tip: If this is a Wikipedia JSON error, it usually means the external API failed or timed out temporarily. Try running the query again.")