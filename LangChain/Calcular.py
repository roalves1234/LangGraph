from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.tools import tool
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import HumanMessage, AIMessage
import os

# Configurar a chave da API OpenAI (defina como variável de ambiente)
# os.environ["OPENAI_API_KEY"] = "sua-chave-aqui"

# Inicializar o modelo LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# =============================================================================
# AGENTE ESPECIALIZADO EM CÁLCULOS MATEMÁTICOS
# =============================================================================

@tool
def calcular(expressao: str) -> str:
    """
    Calcula uma expressão matemática e retorna o resultado.
    Use para resolver cálculos como: 2+2, 10*5, 100/4, 2**3, etc.
    """
    try:
        # Avalia a expressão matemática de forma segura
        resultado = eval(expressao, {"__builtins__": {}}, {})
        return f"O resultado de {expressao} é: {resultado}"
    except Exception as e:
        return f"Erro ao calcular: {str(e)}"


def criar_agente_calculadora():
    """Cria o agente especializado em cálculos matemáticos."""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Você é um agente especializado em cálculos matemáticos.
Sua única função é resolver cálculos matemáticos com precisão.
Use a ferramenta 'calcular' para realizar os cálculos.
Sempre explique o passo a passo quando necessário."""),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    tools = [calcular]
    agent = create_openai_functions_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)


# =============================================================================
# AGENTE DE CONVERSAÇÃO GERAL
# =============================================================================

def criar_agente_conversacao():
    """Cria o agente de conversação geral para perguntas não-matemáticas."""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Você é um assistente amigável e prestativo.
Responda perguntas gerais de forma clara e concisa.
Você NÃO deve resolver cálculos matemáticos - isso é trabalho de outro agente."""),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    # Este agente não precisa de ferramentas específicas
    tools = []
    agent = create_openai_functions_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)


# =============================================================================
# AGENTE ROTEADOR (DETECTOR)
# =============================================================================

def detectar_tipo_pergunta(pergunta: str) -> str:
    """
    Usa o LLM para detectar se a pergunta é sobre cálculo matemático ou não.
    Retorna: 'calculo' ou 'geral'
    """
    prompt = f"""Analise a seguinte pergunta e determine se ela é sobre cálculo matemático ou não.

Pergunta: "{pergunta}"

Responda APENAS com uma palavra:
- "calculo" se a pergunta envolver operações matemáticas, números, cálculos, contas, equações, etc.
- "geral" se for qualquer outro tipo de pergunta

Sua resposta (apenas uma palavra):"""

    resposta = llm.invoke([HumanMessage(content=prompt)])
    tipo = resposta.content.strip().lower()
    
    # Normaliza a resposta
    if "calculo" in tipo or "cálculo" in tipo or "math" in tipo:
        return "calculo"
    return "geral"


# =============================================================================
# SISTEMA DE ROTEAMENTO PRINCIPAL
# =============================================================================

class SistemaMultiAgente:
    """Sistema que roteia perguntas para o agente apropriado."""
    
    def __init__(self):
        self.agente_calculadora = criar_agente_calculadora()
        self.agente_conversacao = criar_agente_conversacao()
        self.historico = []
    
    def processar(self, pergunta: str) -> str:
        """
        Processa uma pergunta, detectando seu tipo e roteando para o agente correto.
        """
        print(f"\n{'='*60}")
        print(f"📝 Pergunta recebida: {pergunta}")
        print(f"{'='*60}")
        
        # Detectar o tipo de pergunta
        tipo = detectar_tipo_pergunta(pergunta)
        print(f"\n🔍 Tipo detectado: {tipo.upper()}")
        
        if tipo == "calculo":
            print("🧮 Roteando para o AGENTE CALCULADORA...")
            resposta = self.agente_calculadora.invoke({
                "input": pergunta,
                "chat_history": self.historico
            })
        else:
            print("💬 Roteando para o AGENTE DE CONVERSAÇÃO...")
            resposta = self.agente_conversacao.invoke({
                "input": pergunta,
                "chat_history": self.historico
            })
        
        # Atualizar histórico
        self.historico.append(HumanMessage(content=pergunta))
        self.historico.append(AIMessage(content=resposta["output"]))
        
        return resposta["output"]


# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    print("🤖 Sistema Multi-Agente LangChain")
    print("=" * 60)
    print("Este sistema detecta automaticamente se sua pergunta é sobre")
    print("cálculos matemáticos e roteia para o agente apropriado.")
    print("Digite 'sair' para encerrar.")
    print("=" * 60)
    
    sistema = SistemaMultiAgente()
    
    # Exemplos de teste
    exemplos = [
        "Quanto é 25 + 37?",
        "Qual é a capital do Brasil?",
        "Calcule 100 dividido por 4",
        "Quem escreveu Dom Quixote?",
        "Quanto é 15 * 8 + 32?",
    ]
    
    print("\n📌 Exemplos de perguntas para testar:")
    for i, exemplo in enumerate(exemplos, 1):
        print(f"   {i}. {exemplo}")
    
    print("\n" + "-" * 60)
    
    while True:
        try:
            pergunta = input("\n🎯 Sua pergunta: ").strip()
            
            if pergunta.lower() == "sair":
                print("\n👋 Até logo!")
                break
            
            if not pergunta:
                print("⚠️ Digite uma pergunta válida.")
                continue
            
            resposta = sistema.processar(pergunta)
            print(f"\n✅ Resposta: {resposta}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Até logo!")
            break
        except Exception as e:
            print(f"\n❌ Erro: {str(e)}")
