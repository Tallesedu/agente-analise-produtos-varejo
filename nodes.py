from langgraph.graph.message import AnyMessage, add_messages
from typing_extensions import TypedDict
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt.tool_node import ToolNode
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from tools import db_query_tool

#from langchain_groq import ChatGroq

def load_llm(id_model, temperature):
  llm = ChatGoogleGenerativeAI(
      model=id_model, temperature=temperature, max_tokens=None, timeout=None, max_retries=2,
  )
  return llm

def load_llm(id_model, temperature):
  llm = ChatGoogleGenerativeAI(
      model=id_model, temperature=temperature, max_tokens=None, timeout=None, max_retries=2,
  )
  return llm

id_model = "models/gemini-2.0-flash" 
temperature = 0.7

llm = load_llm(id_model, temperature)

toolkit = SQLDatabaseToolkit(db=db, llm=llm)
tools_sql = toolkit.get_tools()

class AgentState(TypedDict):
  messages: Annotated[list[AnyMessage], add_messages]
  product: str
  user_request: str
  queries: str
  error: bool
  follow_up: bool
  context: str


default_prompt = """Com base nas avaliações desse produto selecionado, realize as seguintes tarefas, separando claramente cada uma das três seções com títulos e delimitadores como `---`:

1. **Classificação Geral do Sentimento**
Forneça uma descrição breve do sentimento predominante nas avaliações, com base no conteúdo geral dos comentários.
Use uma classificação concisa, como: "Predominantemente Positivo", "Majoritariamente Negativo", ou "Misto, com tendência positiva", etc.

2. **Principais Pontos Positivos e Negativos**
Liste de forma resumida os principais pontos positivos e os principais pontos negativos mencionados pelos clientes.
Destaque os aspectos mais recorrentes ou impactantes. Use marcadores (bullet points) para facilitar a leitura.

3. **Resumo Geral das Avaliações**
Escreva um parágrafo curto que ofereça uma visão geral do que os clientes estão dizendo sobre o produto, capturando o tom, as preocupações, elogios e experiências gerais."""


def list_tables(state: AgentState):
  tool_call = {
      "name": "sql_db_list_tables",
      "args": {},
      "id": "list_tables_1",
      "type": "tool_call"
  }
  user_request = state["messages"][0].content
  if user_request == "":
    user_request = default_prompt
  tool_call_msg = AIMessage(content="[Chamando sql_db_list_tables]", tool_calls=[tool_call])
  list_tables_tool = next(tool for tool in tools_sql if tool.name == "sql_db_list_tables")
  tool_result = list_tables_tool.invoke(tool_call)
  response = AIMessage(content=f"Tabelas disponíveis: {tool_result.content}")

  return {
      "messages": [tool_call_msg, tool_result, response],
      "product": state.get("product", ""),
      "user_request": user_request,
      "queries": 0,
      "error": False,
      "follow_up": True,
      "context": ""
  }


get_schema_tool = next(tool for tool in tools_sql if tool.name == "sql_db_schema")
get_schema_node = ToolNode([get_schema_tool], name="get_schema")

def call_get_schema(state: AgentState):
  llm_with_tools = llm.bind_tools([get_schema_tool], tool_choice="any")
  response = llm_with_tools.invoke(state["messages"])

  return {"messages": [response]}


generate_query_prompt = """Você é um agente projetado para interagir com um banco de dados SQL.
Dada uma pergunta de entrada, crie uma consulta {dialect} correta e pronta para ser executada, com base nas tabelas e colunas disponíveis (se baseie no schema que foi disponibilizado no histórico dessa conversa).
- Leve em consideração o resultado da query presente no histórico da conversa (se houver), e gere uma query que retorne o contexto que falta para responder ao pedido.
- Nunca consulte todas as colunas de uma tabela específica, solicite apenas as colunas relevantes para a pergunta.]
- A menos que o usuário especifique um número específico de exemplos que deseja obter, sempre limite sua consulta a, no máximo, {top_k} resultados.
- NÃO faça nenhuma instrução DML (INSERT, UPDATE, DELETE, DROP etc.) que altere dados no banco de dados.
- Se o pedido estiver relacionado a sentimentos, opiniões ou reviews, gere uma query que traga as reviews do produto indicado.
- Se for um pedido mais geral (como itens mais vendidos, categorias, ou dados agregados), gere uma query apropriada para isso.
- Retorne APENAS a query em formato de string normal, sem aspas no início ou fim. Não retorne mais nada em sua mensagem, sem comentários ou observações.

Gere com base em pedidos do usuário.
Produto selecionado (se aplicável): "{product}".
Pedido: "{user_request}".
Schema: "{schema_db}"
"""


llm_with_tools = llm.bind_tools([db_query_tool])

def generate_query(state: AgentState):
  print("------ Geração da query")

  user_request = state["user_request"]
  product = state.get("product", "").strip()
  product = product.replace("'", "\'")

  query_prompt = generate_query_prompt.format(
      dialect=db.dialect,
      top_k=100,
      user_request=user_request,
      product=product,
      schema_db=add_schema
  )
  print(query_prompt)

  system_message = {
      "role": "system",
      "content": query_prompt
  }

  llm_with_tools = llm.bind_tools([db_query_tool])
  response = llm_with_tools.invoke([system_message] + state["messages"], tool_choice="any")

  return {"messages": [response]}

check_query_prompt = """
You are a SQL expert with a strong attention to detail.
Double check the {dialect} query for common mistakes, including:
- Using NOT IN with NULL values
- Using UNION when UNION ALL should have been used
- Using BETWEEN for exclusive ranges
- Data type mismatch in predicates
- Properly quoting identifiers
- Using the correct number of arguments for functions
- Casting to the correct data type
- Using the proper columns for joins

Important: If there are any of the above mistakes, rewrite the query. If there are no mistakes,
just reproduce the original query. Do not explain or justify, simply return the query itself.

You will call the appropriate tool to execute the query after running this check.
""".format(dialect=db.dialect)

def check_query(state: AgentState):
  print("----- Checagem de query")

  system_message = {
      "role": "system",
      "content": check_query_prompt
  }

  last_msg = state["messages"][-1]
  tool_calls = getattr(last_msg, "tool_calls", None) or last_msg.get("tool_calls")

  if not tool_calls or not isinstance(tool_calls, list):
    raise ValueError("Nenhuma tool_call encontrada na última mensagem.")

  query = tool_calls[0]["args"].get("query", "").strip()
  if not query:
    raise ValueError("Query está vazia. Não é possível verificar.")

  user_message = {"role": "user", "content": query}

  llm_with_tools = llm.bind_tools([db_query_tool])
  response = llm_with_tools.invoke([system_message, user_message])
  response.id = last_msg.id

  return {"messages": [response]}

def execute_query_node(state: AgentState) -> AgentState:
  print("------ Execução da query")
  try:
    msg = state["messages"][-1]
    query = msg.content.replace("```sql","").replace("```","")
    print("Query a ser executada: " + str(query))
    result = db_query_tool.invoke(query)

    state["context"] = state.get("context") + str(result)
    response = AIMessage(content=result)
    return {
        "messages": [response],
        "queries": state["queries"] + 1,
        "error": False,
        "context": state["context"]
    }
  except Exception as e:
    error_msg = AIMessage(content=f"Erro na execução: {str(e)}")
    return {
        "messages": [error_msg],
        "queries": state["queries"] + 1,
        "error": True,
    }
  
max_queries = 2

def final_answer_node(state: AgentState) -> AgentState:
  user_request = state["user_request"]
  query_result = state["context"]
  queries = state["queries"]

  if queries < max_queries:
    print("Query #" + str(state["queries"]))
    condition = """- Antes, avalie se esse resultado já responde completamente a tudo o que foi pedido.
    - Se você achar que falta algo essencial para responder à pergunta (por exemplo, avaliações do produto ou informação específica que foi pedida), retorne como resposta exatamente essa string: __continue__
    - Nesse caso, retorne __continue__ sem aspas ou pontuações no início ou fim. Não retorne mais nada em sua mensagem, não inclua comentários ou observações."""
  else:
    print("Finalizando...")
    condition = ""

  prompt = f"""
  Você é um assistente prestativo, especializado em análise de sentimentos e avaliação de feedback de clientes sobre produtos.
  Com base no pedido do usuário ('{user_request}') e no resultado da consulta SQL (fornecido mais abaixo) gere uma resposta clara e útil em português.
  {condition}
  Resultado da consulta:
  {query_result}
  """
  print(prompt)
  llm_res = llm.invoke([prompt])

  if "__continue__" in llm_res.content.strip().lower():
    state["follow_up"] = True
  else:
    state["follow_up"] = False

  print(llm_res)
  return {
      "messages": [llm_res],
      "follow_up": state["follow_up"]
  }

def should_continue(state: AgentState) -> Literal["generate_query_node", "final_answer_node", END]:
  if state.get("error"):
    if state.get("queries") < max_queries:
      return "generate_query_node"
    else:
      if state.get("context") == "":
        END
  return "final_answer_node"

def have_answer(state: AgentState) -> Literal["generate_query_node", END]:
  if state.get("follow_up"):
    return "generate_query_node"
  else:
    return END
  

workflow = StateGraph(AgentState)

workflow.add_node("list_tables", list_tables)
workflow.add_node("call_get_schema", call_get_schema)
workflow.add_node("get_schema", get_schema_node)
workflow.add_node("generate_query_node", generate_query)
workflow.add_node("check_query_node", check_query)
workflow.add_node("execute_query_node", execute_query_node)
workflow.add_node("final_answer_node", final_answer_node)

workflow.set_entry_point("list_tables")

workflow.add_edge("list_tables", "call_get_schema")
workflow.add_edge("call_get_schema", "get_schema")
workflow.add_edge("get_schema", "generate_query_node")
workflow.add_edge("generate_query_node", "check_query_node")
workflow.add_edge("check_query_node", "execute_query_node")
workflow.add_conditional_edges("execute_query_node", should_continue)
workflow.add_conditional_edges("final_answer_node", have_answer)

agent = workflow.compile()

input = "resuma os pontos negativos"
product = "NELEUS Women's 3 Pack Compression Shirts Long Sleeve Yoga Athletic Running T Shirt"

for step in agent.stream(
    {"product": product, "messages": [{"role": "user", "content": input}]},
    stream_mode = "values",
):
  step["messages"][-1].pretty_print()