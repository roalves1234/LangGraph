"""
Agno - Fluxo Condicional com Gerente
O Gerente roteia o texto para correção de ortografia e gramática condicionalmente.
Equivalente ao LangGraph Condicional.py, implementado com framework Agno.
"""

from typing import Iterator
from pydantic import BaseModel, Field
from agno.agent import Agent, RunResponse
from agno.models.openai import OpenAIChat
from agno.workflow import Workflow


# ============== ESTADO DO WORKFLOW ==============

class TextoState(BaseModel):
    """Estado compartilhado entre os passos do workflow."""
    texto: str = Field(..., description="O texto a ser corrigido")
    ortografia_corrigida: bool = Field(default=False, description="Flag indicando se ortografia foi corrigida")
    gramatica_corrigida: bool = Field(default=False, description="Flag indicando se gramática foi corrigida")


# ============== AGENTES ==============

agente_ortografia = Agent(
    name="Corretor de Ortografia",
    model=OpenAIChat(id="gpt-4o-mini", temperature=0.5),
    instructions="""Você é um especialista em correção ortográfica.
Corrija APENAS os erros de ortografia do texto fornecido.
Não altere a gramática, pontuação ou estrutura das frases.
Retorne apenas o texto corrigido, sem explicações.""",
    markdown=False
)

agente_gramatica = Agent(
    name="Corretor de Gramática",
    model=OpenAIChat(id="gpt-4o-mini", temperature=0.5),
    instructions="""Você é um especialista em correção gramatical.
Corrija APENAS os erros de gramática do texto fornecido.
Isso inclui concordância verbal, concordância nominal, regência e pontuação.
Não altere o significado ou o estilo do texto.
Retorne apenas o texto corrigido, sem explicações.""",
    markdown=False
)


# ============== WORKFLOW DE CORREÇÃO ==============

class WorkflowCorrecao(Workflow):
    """
    Workflow condicional que coordena a correção de texto.
    O gerente analisa o estado e decide qual correção aplicar.
    Fluxo: Gerente -> Ortografia -> Gerente -> Gramática -> Gerente -> Fim
    """
    
    description: str = "Workflow de correção de texto com roteamento condicional"
    
    def run(self, texto: str) -> Iterator[RunResponse]:
        """
        Executa o workflow de correção condicional.
        
        Args:
            texto: O texto a ser corrigido
            
        Yields:
            RunResponse com o progresso e resultado final
        """
        # Inicializa o estado
        state = TextoState(
            texto=texto,
            ortografia_corrigida=False,
            gramatica_corrigida=False
        )
        
        # Loop do gerente - continua até todas as correções serem aplicadas
        while True:
            # Gerente analisa o estado
            proximo_passo = self._gerente_decide(state)
            
            if proximo_passo == "corrigir_ortografia":
                # Aplica correção de ortografia
                state = self._corrigir_ortografia(state)
                yield RunResponse(content=f"📝 Ortografia corrigida: {state.texto[:50]}...")
                
            elif proximo_passo == "corrigir_gramatica":
                # Aplica correção de gramática
                state = self._corrigir_gramatica(state)
                yield RunResponse(content=f"📖 Gramática corrigida: {state.texto[:50]}...")
                
            else:
                # Fim do fluxo
                print("   ✅ Texto completamente corrigido! Finalizando...")
                yield RunResponse(content=state.texto)
                break
    
    def _gerente_decide(self, state: TextoState) -> str:
        """
        Função de roteamento condicional.
        Decide para qual passo o fluxo deve ir baseado no estado atual.
        """
        print(f"\n🎯 GERENTE analisando...")
        print(f"   Texto atual: {state.texto[:50]}...")
        print(f"   Ortografia corrigida: {state.ortografia_corrigida}")
        print(f"   Gramática corrigida: {state.gramatica_corrigida}")
        
        if not state.ortografia_corrigida:
            print("   ➡️  Encaminhando para correção de ORTOGRAFIA")
            return "corrigir_ortografia"
        elif not state.gramatica_corrigida:
            print("   ➡️  Encaminhando para correção de GRAMÁTICA")
            return "corrigir_gramatica"
        else:
            return "fim"
    
    def _corrigir_ortografia(self, state: TextoState) -> TextoState:
        """Aplica correção de ortografia no texto."""
        print("\n📝 Corrigindo ORTOGRAFIA...")
        
        response: RunResponse = agente_ortografia.run(state.texto)
        texto_corrigido = response.content
        
        print(f"   Resultado: {texto_corrigido[:50]}...")
        
        return TextoState(
            texto=texto_corrigido,
            ortografia_corrigida=True,
            gramatica_corrigida=state.gramatica_corrigida
        )
    
    def _corrigir_gramatica(self, state: TextoState) -> TextoState:
        """Aplica correção de gramática no texto."""
        print("\n📖 Corrigindo GRAMÁTICA...")
        
        response: RunResponse = agente_gramatica.run(state.texto)
        texto_corrigido = response.content
        
        print(f"   Resultado: {texto_corrigido[:50]}...")
        
        return TextoState(
            texto=texto_corrigido,
            ortografia_corrigida=state.ortografia_corrigida,
            gramatica_corrigida=True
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
    print("🚀 INICIANDO FLUXO DE CORREÇÃO DE TEXTO COM AGNO")
    print("=" * 60)
    print(f"\n📄 Texto original:\n{texto_exemplo}")
    print("=" * 60)
    
    # Cria e executa o Workflow
    workflow = WorkflowCorrecao()
    
    # Executa o workflow e coleta o resultado final
    resultado_final = None
    for response in workflow.run(texto_exemplo.strip()):
        resultado_final = response.content
    
    print("\n" + "=" * 60)
    print("🎉 RESULTADO FINAL")
    print("=" * 60)
    print(f"\n📄 Texto corrigido:\n{resultado_final}")
    print("\n" + "=" * 60)
