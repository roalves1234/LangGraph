from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain

# Inicializa o modelo LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# =============================================================================
# CHAIN 1: Corretor de Ortografia
# =============================================================================
prompt_ortografia = PromptTemplate(
    input_variables=["texto"],
    template="""Você é um especialista em correção ortográfica de textos em português.
Sua única tarefa é corrigir erros de ortografia no texto fornecido.
- Corrija palavras escritas incorretamente
- Corrija acentuação incorreta ou faltante
- Não altere a gramática, pontuação ou estrutura das frases
- Retorne apenas o texto corrigido, sem explicações adicionais

Texto: {texto}

Texto corrigido:"""
)

chain_ortografia = LLMChain(
    llm=llm,
    prompt=prompt_ortografia,
    output_key="texto_ortografia_corrigida"
)

# =============================================================================
# CHAIN 2: Corretor de Gramática
# =============================================================================
prompt_gramatica = PromptTemplate(
    input_variables=["texto_ortografia_corrigida"],
    template="""Você é um especialista em correção gramatical de textos em português.
Sua única tarefa é corrigir erros gramaticais no texto fornecido.
- Corrija concordância verbal e nominal
- Corrija regência verbal e nominal
- Corrija pontuação incorreta ou faltante
- Corrija estrutura das frases quando necessário
- Retorne apenas o texto corrigido, sem explicações adicionais

Texto: {texto_ortografia_corrigida}

Texto corrigido:"""
)

chain_gramatica = LLMChain(
    llm=llm,
    prompt=prompt_gramatica,
    output_key="texto_final"
)

# =============================================================================
# SEQUENTIAL CHAIN: Ortografia -> Gramática
# =============================================================================
cadeia_correcao = SequentialChain(
    chains=[chain_ortografia, chain_gramatica],
    input_variables=["texto"],
    output_variables=["texto_final"],
    verbose=False
)


def corrigir_texto(texto: str) -> str:
    """
    Executa as duas chains em sequência usando SequentialChain:
    1. Primeiro corrige a ortografia
    2. Depois corrige a gramática
    
    Args:
        texto: Texto com possíveis erros de ortografia e gramática
        
    Returns:
        Texto final corrigido
    """
    resultado = cadeia_correcao.invoke({"texto": texto})
    
    return resultado["texto_final"]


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
