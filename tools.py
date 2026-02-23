from langchain_core.tools import tool

@tool
def db_query_tool(query: str) -> str:
  """
  Execute uma consulta SQL no banco de dados e retorne o resultado.
  Se a consulta for inválida ou não retornar nenhum resultado, uma mensagem de erro será retornada.
  Em caso de erro, o usuário é aconselhado a reescrever a consulta e tentar novamente.
  """
  result = db.run_no_throw(query) # none
  if not result:
    return "Erro: A consulta falhou. Reescreva sua consulta e tente novamente."
  return result