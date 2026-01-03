"""
LangGraph - Fluxo Condicional com Gerente
O Gerente roteia o texto para correção de ortografia e gramática condicionalmente.
"""

from typing import TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END


# Configurar a chave da API OpenAI (defina como variável de ambiente)
# os.environ["OPENAI_API_KEY"] = "sua-chave-aqui"

# Inicializa o modelo LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)


class TextoState(TypedDict):
    """Estado compartilhado entre os nós do grafo."""
    texto: str
    ortografia_corrigida: bool
    gramatica_corrigida: bool


# ============== PROMPTS ==============

prompt_ortografia = ChatPromptTemplate.from_messages([
    ("system", """Você é um especialista em correção ortográfica.
Corrija APENAS os erros de ortografia do texto fornecido.
Não altere a gramática, pontuação ou estrutura das frases.
Retorne apenas o texto corrigido, sem explicações."""),
    ("human", "{texto}")
])

prompt_gramatica = ChatPromptTemplate.from_messages([
    ("system", """Você é um especialista em correção gramatical.
Corrija APENAS os erros de gramática do texto fornecido.
Isso inclui concordância verbal, concordância nominal, regência e pontuação.
Não altere o significado ou o estilo do texto.
Retorne apenas o texto corrigido, sem explicações."""),
    ("human", "{texto}")
])


# ============== NÓS DO GRAFO ==============

def gerente(state: TextoState) -> TextoState:
    """
    Nó Gerente - Analisa o estado atual e decide o próximo passo.
    Este nó não modifica o estado, apenas serve como ponto de decisão.
    """
    print(f"\n🎯 GERENTE analisando...")
    print(f"   Texto atual: {state['texto'][:50]}...")
    print(f"   Ortografia corrigida: {state.get('ortografia_corrigida', False)}")
    print(f"   Gramática corrigida: {state.get('gramatica_corrigida', False)}")
    
    # Retorna o estado sem modificações
    return {}


def corrigir_ortografia(state: TextoState) -> TextoState:
    """Nó que corrige erros de ortografia no texto."""
    print("\n📝 Corrigindo ORTOGRAFIA...")
    
    chain = prompt_ortografia | llm
    resultado = chain.invoke({"texto": state["texto"]})
    
    texto_corrigido = resultado.content
    print(f"   Resultado: {texto_corrigido[:50]}...")
    
    return {
        "texto": texto_corrigido,
        "ortografia_corrigida": True
    }


def corrigir_gramatica(state: TextoState) -> TextoState:
    """Nó que corrige erros de gramática no texto."""
    print("\n📖 Corrigindo GRAMÁTICA...")
    
    chain = prompt_gramatica | llm
    resultado = chain.invoke({"texto": state["texto"]})
    
    texto_corrigido = resultado.content
    print(f"   Resultado: {texto_corrigido[:50]}...")
    
    return {
        "texto": texto_corrigido,
        "gramatica_corrigida": True
    }


# ============== FUNÇÃO DE ROTEAMENTO ==============

def decidir_proximo_passo(state: TextoState) -> str:
    """
    Função de roteamento condicional.
    Decide para qual nó o fluxo deve ir baseado no estado atual.
    """
    ortografia_ok = state.get("ortografia_corrigida", False)
    gramatica_ok = state.get("gramatica_corrigida", False)
    
    if not ortografia_ok:
        print("   ➡️  Encaminhando para correção de ORTOGRAFIA")
        return "corrigir_ortografia"
    elif not gramatica_ok:
        print("   ➡️  Encaminhando para correção de GRAMÁTICA")
        return "corrigir_gramatica"
    else:
        print("   ✅ Texto completamente corrigido! Finalizando...")
        return END


# ============== CONSTRUÇÃO DO GRAFO ==============

# Cria o grafo com o estado definido
grafo = StateGraph(TextoState)

# Adiciona os nós
grafo.add_node("gerente", gerente)
grafo.add_node("corrigir_ortografia", corrigir_ortografia)
grafo.add_node("corrigir_gramatica", corrigir_gramatica)

# Define o ponto de entrada
grafo.add_edge(START, "gerente")

# Adiciona arestas condicionais do gerente
grafo.add_conditional_edges(
    "gerente",
    decidir_proximo_passo,
    {
        "corrigir_ortografia": "corrigir_ortografia",
        "corrigir_gramatica": "corrigir_gramatica",
        END: END
    }
)

# Os nós de correção retornam ao gerente
grafo.add_edge("corrigir_ortografia", "gerente")
grafo.add_edge("corrigir_gramatica", "gerente")

# Compila o grafo
app = grafo.compile()


# ============== EXECUÇÃO ==============

if __name__ == "__main__":
    # Texto de exemplo com erros de ortografia e gramática
    texto_exemplo = """
    Oje eu fui no mercado e comprei muitas coisas. As maçãs estava muito bonitas 
    e eu decidiu levar varias. O vendedor foi muito simpático e me ajudou a escolher 
    as melhores frutas. Eu tambem comprei pães e leiti para o café da manhã.
    """
    
    print("=" * 60)
    print("🚀 INICIANDO FLUXO DE CORREÇÃO DE TEXTO")
    print("=" * 60)
    print(f"\n📄 Texto original:\n{texto_exemplo}")
    print("=" * 60)
    
    # Executa o grafo
    resultado = app.invoke({
        "texto": texto_exemplo.strip(),
        "ortografia_corrigida": False,
        "gramatica_corrigida": False
    })
    
    print("\n" + "=" * 60)
    print("🎉 RESULTADO FINAL")
    print("=" * 60)
    print(f"\n📄 Texto corrigido:\n{resultado['texto']}")
    print("\n" + "=" * 60)
