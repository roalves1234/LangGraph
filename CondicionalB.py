"""
LangGraph - Fluxo Inteligente com Gerente LLM
O Gerente usa IA para analisar o texto e decidir qual correção aplicar.
Sem lógica tradicional - o próprio LLM decide o fluxo.
"""

from typing import TypedDict, Optional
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
    proxima_acao: Optional[str]  # Decisão do LLM: "ortografia", "gramatica" ou "finalizar"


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

prompt_gerente = ChatPromptTemplate.from_messages([
    ("system", """Você é um gerente especialista em revisão de textos.
Analise cuidadosamente o texto fornecido e decida qual tipo de correção é mais necessária.

Regras de análise:
- Se houver palavras escritas incorretamente (ex: "oje" em vez de "hoje", "leiti" em vez de "leite"), priorize ORTOGRAFIA
- Se houver erros de concordância, regência ou pontuação (ex: "as maçãs estava" em vez de "as maçãs estavam"), priorize GRAMATICA  
- Se o texto já estiver correto em ambos os aspectos, responda FINALIZAR

Responda APENAS com UMA palavra:
- ortografia
- gramatica
- finalizar"""),
    ("human", "{texto}")
])


# ============== NÓS DO GRAFO ==============

def gerente(state: TextoState) -> TextoState:
    """
    Nó Gerente - Usa o LLM para analisar o texto e decidir o próximo passo.
    O próprio modelo de IA avalia qual correção é necessária.
    """
    print(f"\n🎯 GERENTE analisando com IA...")
    print(f"   Texto atual: {state['texto'][:50]}...")
    
    # LLM analisa o texto e decide a próxima ação
    chain = prompt_gerente | llm
    resultado = chain.invoke({"texto": state["texto"]})
    
    decisao = resultado.content.strip().lower()
    print(f"   🤖 Decisão do LLM: {decisao}")
    
    return {"proxima_acao": decisao}


def corrigir_ortografia(state: TextoState) -> TextoState:
    """Nó que corrige erros de ortografia no texto."""
    print("\n📝 Corrigindo ORTOGRAFIA...")
    
    chain = prompt_ortografia | llm
    resultado = chain.invoke({"texto": state["texto"]})
    
    texto_corrigido = resultado.content
    print(f"   Resultado: {texto_corrigido[:50]}...")
    
    return {"texto": texto_corrigido}


def corrigir_gramatica(state: TextoState) -> TextoState:
    """Nó que corrige erros de gramática no texto."""
    print("\n📖 Corrigindo GRAMÁTICA...")
    
    chain = prompt_gramatica | llm
    resultado = chain.invoke({"texto": state["texto"]})
    
    texto_corrigido = resultado.content
    print(f"   Resultado: {texto_corrigido[:50]}...")
    
    return {"texto": texto_corrigido}


# ============== FUNÇÃO DE ROTEAMENTO ==============

def decidir_proximo_passo(state: TextoState) -> str:
    """
    Função de roteamento baseada na decisão do LLM.
    Apenas lê a decisão do gerente e roteia para o nó correspondente.
    """
    acao = state.get("proxima_acao", "").lower()
    
    if "ortografia" in acao:
        print("   ➡️  Encaminhando para correção de ORTOGRAFIA")
        return "corrigir_ortografia"
    elif "gramatica" in acao:
        print("   ➡️  Encaminhando para correção de GRAMÁTICA")
        return "corrigir_gramatica"
    else:
        print("   ✅ LLM decidiu: texto pronto! Finalizando...")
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
        "proxima_acao": None
    })
    
    print("\n" + "=" * 60)
    print("🎉 RESULTADO FINAL")
    print("=" * 60)
    print(f"\n📄 Texto corrigido:\n{resultado['texto']}")
    print("\n" + "=" * 60)
