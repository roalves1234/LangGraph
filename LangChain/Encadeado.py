from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Inicializa o modelo LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Parser para converter a saída em string
parser = StrOutputParser()

# =============================================================================
# AGENTE 1: Corretor de Ortografia
# =============================================================================
prompt_ortografia = ChatPromptTemplate.from_messages([
    ("system", """Você é um especialista em correção ortográfica de textos em português.
Sua única tarefa é corrigir erros de ortografia no texto fornecido.
- Corrija palavras escritas incorretamente
- Corrija acentuação incorreta ou faltante
- Não altere a gramática, pontuação ou estrutura das frases
- Retorne apenas o texto corrigido, sem explicações adicionais"""),
    ("human", "{texto}")
])

agente_ortografia = prompt_ortografia | llm | parser

# =============================================================================
# AGENTE 2: Corretor de Gramática
# =============================================================================
prompt_gramatica = ChatPromptTemplate.from_messages([
    ("system", """Você é um especialista em correção gramatical de textos em português.
Sua única tarefa é corrigir erros gramaticais no texto fornecido.
- Corrija concordância verbal e nominal
- Corrija regência verbal e nominal
- Corrija pontuação incorreta ou faltante
- Corrija estrutura das frases quando necessário
- Retorne apenas o texto corrigido, sem explicações adicionais"""),
    ("human", "{texto}")
])

agente_gramatica = prompt_gramatica | llm | parser

# =============================================================================
# CADEIA ENCADEADA: Ortografia -> Gramática
# =============================================================================
def corrigir_texto(texto: str) -> dict:
    """
    Executa os dois agentes em sequência:
    1. Primeiro corrige a ortografia
    2. Depois corrige a gramática
    
    Args:
        texto: Texto com possíveis erros de ortografia e gramática
        
    Returns:
        Dicionário com o texto original, texto após correção ortográfica
        e texto final após correção gramatical
    """
    # Etapa 1: Correção ortográfica
    texto_ortografia_corrigida = agente_ortografia.invoke({"texto": texto})
    
    # Etapa 2: Correção gramatical (recebe o texto já corrigido ortograficamente)
    texto_gramatica_corrigida = agente_gramatica.invoke({"texto": texto_ortografia_corrigida})
    
    return {
        "texto_original": texto,
        "apos_ortografia": texto_ortografia_corrigida,
        "texto_final": texto_gramatica_corrigida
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
