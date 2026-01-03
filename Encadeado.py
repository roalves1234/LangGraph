from typing import TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

# Inicializa o modelo LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# =============================================================================
# DEFINIÇÃO DO STATE
# =============================================================================
class TextoState(TypedDict):
    """Estado compartilhado entre os nós do grafo."""
    texto_original: str
    texto_ortografia_corrigida: str
    texto_final: str


# =============================================================================
# NODE 1: Corretor de Ortografia
# =============================================================================
prompt_ortografia = ChatPromptTemplate.from_messages([
    ("system", """Você é um especialista em correção ortográfica de textos em português.
Sua única tarefa é corrigir erros de ortografia no texto fornecido.
- Corrija palavras escritas incorretamente
- Corrija acentuação incorreta ou faltante
- Não altere a gramática, pontuação ou estrutura das frases
- Retorne apenas o texto corrigido, sem explicações adicionais"""),
    ("human", "Texto: {texto}\n\nTexto corrigido:")
])


def corrigir_ortografia(state: TextoState) -> TextoState:
    """Nó que corrige erros de ortografia no texto."""
    chain = prompt_ortografia | llm
    resultado = chain.invoke({"texto": state["texto_original"]})
    return {"texto_ortografia_corrigida": resultado.content}


# =============================================================================
# NODE 2: Corretor de Gramática
# =============================================================================
prompt_gramatica = ChatPromptTemplate.from_messages([
    ("system", """Você é um especialista em correção gramatical de textos em português.
Sua única tarefa é corrigir erros gramaticais no texto fornecido.
- Corrija concordância verbal e nominal
- Corrija regência verbal e nominal
- Corrija pontuação incorreta ou faltante
- Corrija estrutura das frases quando necessário
- Retorne apenas o texto corrigido, sem explicações adicionais"""),
    ("human", "Texto: {texto}\n\nTexto corrigido:")
])


def corrigir_gramatica(state: TextoState) -> TextoState:
    """Nó que corrige erros gramaticais no texto."""
    chain = prompt_gramatica | llm
    resultado = chain.invoke({"texto": state["texto_ortografia_corrigida"]})
    return {"texto_final": resultado.content}


# =============================================================================
# CONSTRUÇÃO DO GRAFO: Ortografia -> Gramática
# =============================================================================
# Cria o grafo com o estado definido
grafo = StateGraph(TextoState)

# Adiciona os nós
grafo.add_node("corrigir_ortografia", corrigir_ortografia)
grafo.add_node("corrigir_gramatica", corrigir_gramatica)

# Define as arestas (fluxo de execução)
grafo.add_edge(START, "corrigir_ortografia")
grafo.add_edge("corrigir_ortografia", "corrigir_gramatica")
grafo.add_edge("corrigir_gramatica", END)

# Compila o grafo
app = grafo.compile()


def corrigir_texto(texto: str) -> dict:
    """
    Executa o grafo de correção em sequência:
    1. Primeiro corrige a ortografia
    2. Depois corrige a gramática
    
    Args:
        texto: Texto com possíveis erros de ortografia e gramática
        
    Returns:
        Dicionário com texto original, após ortografia e texto final
    """
    resultado = app.invoke({"texto_original": texto})
    
    return {
        "texto_original": resultado["texto_original"],
        "apos_ortografia": resultado["texto_ortografia_corrigida"],
        "texto_final": resultado["texto_final"]
    }


# =============================================================================
# EXEMPLO DE USO
# =============================================================================
if __name__ == "__main__":
    # Texto de exemplo com erros de ortografia e gramática
    texto_teste = """
    Eu fui na loja onten e comprei muitas coisas. Os menino estava feliz 
    porque ganharam presentis. A professora disse que nós vai precisar 
    estudar mais para a prova. Minha mãe faseu um bolo delisioso e todos 
    nós comemos rapido.
    """
    
    print("=" * 60)
    print("SISTEMA DE CORREÇÃO DE TEXTO COM AGENTES ENCADEADOS")
    print("=" * 60)
    
    resultado = corrigir_texto(texto_teste)
    
    print("\n📝 TEXTO ORIGINAL:")
    print("-" * 40)
    print(resultado["texto_original"])
    
    print("\n✏️ APÓS CORREÇÃO ORTOGRÁFICA (Agente 1):")
    print("-" * 40)
    print(resultado["apos_ortografia"])
    
    print("\n✅ TEXTO FINAL - APÓS CORREÇÃO GRAMATICAL (Agente 2):")
    print("-" * 40)
    print(resultado["texto_final"])
