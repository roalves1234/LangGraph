"""
Agno - Fluxo Inteligente com Gerente e Delegação Automática
O Gerente (Team Leader) delega automaticamente para os agentes especialistas.
Similar ao CrewAI hierarchical - sem lógica tradicional, delegação nativa do framework.
"""

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.team import Team


# ============== AGENTES ESPECIALISTAS ==============

agente_ortografia = Agent(
    name="Especialista em Ortografia",
    role="Corrigir erros de ortografia em textos",
    model=OpenAIChat(id="gpt-4o-mini", temperature=0.3),
    instructions=[
        "Você é um especialista em correção ortográfica da língua portuguesa.",
        "Corrija APENAS os erros de ortografia do texto fornecido.",
        "Exemplos: 'oje' → 'hoje', 'leiti' → 'leite', 'tambem' → 'também', 'varias' → 'várias'.",
        "Não altere a gramática, pontuação ou estrutura das frases.",
        "Retorne APENAS o texto corrigido, sem explicações.",
    ],
    markdown=False
)

agente_gramatica = Agent(
    name="Especialista em Gramática",
    role="Corrigir erros gramaticais em textos",
    model=OpenAIChat(id="gpt-4o-mini", temperature=0.3),
    instructions=[
        "Você é um especialista em correção gramatical da língua portuguesa.",
        "Corrija APENAS os erros de gramática do texto fornecido.",
        "Isso inclui concordância verbal, concordância nominal, regência e pontuação.",
        "Exemplos: 'as maçãs estava' → 'as maçãs estavam', 'eu decidiu' → 'eu decidi'.",
        "Não altere o significado ou o estilo do texto.",
        "Retorne APENAS o texto corrigido, sem explicações.",
    ],
    markdown=False
)


# ============== TEAM COM DELEGAÇÃO AUTOMÁTICA ==============

equipe_revisao = Team(
    name="Equipe de Revisão de Textos",
    model=OpenAIChat(id="gpt-4o-mini", temperature=0.2),
    members=[agente_ortografia, agente_gramatica],
    instructions=[
        "Você é o gerente de uma equipe de revisão de textos em português.",
        "Sua função é coordenar a correção completa do texto delegando aos especialistas.",
        "",
        "PROCESSO DE REVISÃO:",
        "1. Analise o texto em busca de erros de ortografia e gramática",
        "2. Delegue a correção de ORTOGRAFIA ao 'Especialista em Ortografia' se houver palavras escritas incorretamente",
        "3. Delegue a correção de GRAMÁTICA ao 'Especialista em Gramática' se houver erros de concordância ou pontuação",
        "4. Você pode delegar para ambos os especialistas se necessário",
        "5. Após as correções, apresente o texto final completamente revisado",
        "",
        "IMPORTANTE: Sempre delegue as correções específicas aos especialistas apropriados.",
        "Não tente corrigir o texto sozinho - use sua equipe!",
    ],
    show_members_responses=True,
    markdown=False
)


# ============== EXECUÇÃO ==============

if __name__ == "__main__":
    # Texto de exemplo com erros de ortografia e gramática
    texto_exemplo = """
    Oje eu fui no mercado e comprei muitas coisas. As maçãs estava muito bonitas 
    e eu decidiu levar varias. O vendedor foi muito simpático e me ajudou a escolher 
    as melhores frutas. Eu tambem comprei pães e leiti para o café da manhã.
    """
    
    print("=" * 60)
    print("🚀 FLUXO COM DELEGAÇÃO AUTOMÁTICA - AGNO TEAM")
    print("=" * 60)
    print(f"\n📄 Texto original:\n{texto_exemplo}")
    print("=" * 60)
    
    # Executa o Team - o gerente delega automaticamente aos especialistas
    equipe_revisao.print_response(
        message=f"Revise e corrija completamente este texto:\n\n{texto_exemplo.strip()}",
        stream=True
    )
    
    print("\n" + "=" * 60)
