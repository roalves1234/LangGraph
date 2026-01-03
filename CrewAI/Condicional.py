"""
CrewAI - Fluxo Inteligente com Gerente Hierárquico
O Gerente usa IA para analisar o texto e delegar correções aos agentes especialistas.
Usa Process.hierarchical para que o manager coordene dinamicamente os agentes.
"""

from crewai import Agent, Task, Crew, Process


# ============== AGENTES ==============

agente_ortografia = Agent(
    role="Especialista em Ortografia",
    goal="Corrigir todos os erros de ortografia no texto fornecido",
    backstory="""Você é um especialista em correção ortográfica da língua portuguesa.
    Seu trabalho é identificar e corrigir palavras escritas incorretamente, 
    como 'oje' para 'hoje', 'leiti' para 'leite', etc.
    Você NÃO altera gramática, pontuação ou estrutura das frases.
    Retorna apenas o texto corrigido, sem explicações.""",
    verbose=True,
    allow_delegation=False
)

agente_gramatica = Agent(
    role="Especialista em Gramática",
    goal="Corrigir todos os erros gramaticais no texto fornecido",
    backstory="""Você é um especialista em correção gramatical da língua portuguesa.
    Seu trabalho é corrigir erros de concordância verbal, concordância nominal, 
    regência e pontuação. Por exemplo: 'as maçãs estava' para 'as maçãs estavam'.
    Você NÃO altera o significado ou o estilo do texto.
    Retorna apenas o texto corrigido, sem explicações.""",
    verbose=True,
    allow_delegation=False
)

agente_gerente = Agent(
    role="Gerente de Revisão de Textos",
    goal="Coordenar a revisão completa do texto delegando tarefas aos especialistas apropriados",
    backstory="""Você é um gerente especialista em revisão de textos.
    Sua função é analisar textos e decidir qual tipo de correção é necessária:
    
    - Se houver palavras escritas incorretamente, delegue ao Especialista em Ortografia
    - Se houver erros de concordância, regência ou pontuação, delegue ao Especialista em Gramática
    - Você pode delegar múltiplas correções se necessário
    
    Você coordena o trabalho dos especialistas para garantir que o texto final 
    esteja completamente correto em ortografia e gramática.""",
    verbose=True,
    allow_delegation=True
)


# ============== TAREFAS ==============

def criar_tarefa_correcao(texto: str) -> Task:
    """Cria a tarefa principal de correção de texto."""
    return Task(
        description=f"""Analise o seguinte texto e coordene sua correção completa:

TEXTO A CORRIGIR:
{texto}

INSTRUÇÕES:
1. Analise o texto em busca de erros de ortografia e gramática
2. Delegue a correção de ortografia ao Especialista em Ortografia se necessário
3. Delegue a correção de gramática ao Especialista em Gramática se necessário
4. Garanta que todas as correções foram aplicadas
5. Retorne o texto completamente corrigido""",
        expected_output="O texto completamente corrigido, sem erros de ortografia ou gramática.",
        agent=agente_gerente
    )


# ============== CREW ==============

def criar_crew(texto: str) -> Crew:
    """Cria o Crew com processo hierárquico."""
    tarefa = criar_tarefa_correcao(texto)
    
    return Crew(
        agents=[agente_gerente, agente_ortografia, agente_gramatica],
        tasks=[tarefa],
        process=Process.hierarchical,
        manager_agent=agente_gerente,
        verbose=True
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
    print("🚀 INICIANDO FLUXO DE CORREÇÃO DE TEXTO COM CREWAI")
    print("=" * 60)
    print(f"\n📄 Texto original:\n{texto_exemplo}")
    print("=" * 60)
    
    # Cria e executa o Crew
    crew = criar_crew(texto_exemplo.strip())
    resultado = crew.kickoff()
    
    print("\n" + "=" * 60)
    print("🎉 RESULTADO FINAL")
    print("=" * 60)
    print(f"\n📄 Texto corrigido:\n{resultado.raw}")
    print("\n" + "=" * 60)
