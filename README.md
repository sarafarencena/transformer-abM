# Ponderada: um Transformer para o abM

**Nome:** Sara Maria Farencena Sbardelotto
**Matrícula:** A2025.1A.0180

Implementação, do zero e em PyTorch, de um Transformer pequeno para o abM, uma sequência de símbolos com um M em posição sorteada cuja resposta é o símbolo que está `gap` posições antes do M. A minha matrícula define a variante com `gap = 2`, `k = 4` símbolos (a, b, c, d) e semente 509574.

## Como rodar os testes

```sh
python -m pip install -r requirements.txt
python -m pytest testes -q
```

Para refazer os experimentos, basta abrir `ponderada.ipynb` e executar todas as células em ordem. A execução leva cerca de 4 minutos em CPU e grava `resultados.json`.

## O que está no repositório

Em `modelo.py` estão a codificação de posição senoidal, a atenção com várias cabeças (sem `nn.MultiheadAttention` nem `scaled_dot_product_attention`) e o bloco do encoder com pré-normalização. Em `analise.py` estão a regra da maioria e o teste de troca. O `abm.py`, os testes em `testes/` e os hiperparâmetros do notebook são os originais. O `ponderada.ipynb` está salvo com as saídas, o `resultados.json` é o da última execução e o `caderno.pdf` traz as contas e a análise individual.

## Resultados principais

| Experimento | Resultado |
| --- | --- |
| Acaso / regra da maioria | 0,25 / 0,391 |
| Transformer completo (17.444 parâmetros) | 1,000 |
| Transformer sem posição | 0,3715 (concorda com a maioria em 74,6% dos casos) |
| Escala da posição 0,1 / 0,3 / 1 / 3 | 0,3855 / 0,9975 / 1,000 / 1,000 |
| M em posições vistas / não vistas no treino | 1,000 / 0,2575 |
| Atenção do M no alvo, camada 1 (cabeças 0 e 1) | 0,958 e 0,883, contra 0,0625 se fosse uniforme |
| Teste de troca, completo (segue / muda controle) | 1,000 / 0,000 |
| Comprimento 16: Transformer / RNN / LSTM | 1,000 / 1,000 / 1,000 |
| Comprimento 40: Transformer / RNN / LSTM | 1,000 / 0,982 / 1,000 |
| Comprimento 40, RNN com distância 30+ | 0,936 |

## Um Transformer resolve o abM melhor que uma RNN? O que os seus próprios números sustentam, e o que não sustentam?

Na minha variante, com sequências de 16 símbolos, não. Os três modelos chegaram a 100% de acurácia no teste, em todas as faixas de distância, e o Transformer ainda usa mais parâmetros (17.444, contra 13.028 da RNN simples e 16.100 da LSTM). Com `gap = 2` a tarefa é curta o bastante para que até a RNN simples carregue o alvo até o fim sem perder informação. A diferença só aparece nas sequências de 40 símbolos, e só contra a RNN simples, que cai para 98,2% no geral e para 93,6% quando o alvo está a 30 ou mais passos do fim, enquanto o Transformer e a LSTM continuam em 100%. Então o que dá para dizer é que o Transformer não sofre com a distância, porque o M consulta o alvo diretamente em vez de depender de uma memória que passa por todos os passos, e que essa vantagem só aparece quando a distância cresce. Contra a LSTM, meus números mostram empate.

Os números sustentam bem que o Transformer resolve o abM do jeito certo, e não por algum atalho. Sem posição ele fica em 37%, abaixo da própria regra da maioria e concordando com ela em três quartos dos casos, o que mostra que, sem saber a ordem, só resta contar símbolos. Com posição, a segunda camada concentra quase toda a atenção do M no alvo, e o teste de troca confirma que isso é causal, já que trocar o símbolo do alvo muda a resposta em 100% das vezes e trocar o vizinho não muda nada. A escala da posição também importa, já que com 0,1 o sinal de posição fica fraco demais perto do embedding e o modelo volta ao nível da maioria, e a partir de 0,3 ele já resolve.

O que os números não sustentam é a ideia de que o Transformer generaliza a regra. Quando o treino só tem o M antes da posição 11, ele acerta 100% nas posições vistas e 25,75% nas não vistas, praticamente o acaso. Ele aprendeu o que fazer em cada posição que viu, e não "olhe duas casas para trás" como uma regra relativa, o que é coerente com a codificação de posição absoluta. Também não dá para afirmar que o Transformer é melhor que a LSTM, nem tratar a diferença de 98,2% para 100% como definitiva, porque cada configuração foi treinada uma única vez, com uma semente, numa única variante e sem medir tempo de treino. Uma conclusão mais firme exige repetir os treinos com várias sementes, o que fiz no complemento abaixo.

## Complemento: os resultados se repetem com outras sementes?

Esta seção é uma parte a mais da atividade e não altera a entrega obrigatória. Como cada modelo do notebook principal foi treinado uma vez só, testei a minha própria ressalva repetindo os experimentos com 5 sementes, com os mesmos dados e hiperparâmetros. O código e as saídas estão em `extras/ir_alem.ipynb` e os números em `extras/resultados_extra.json`.

| Experimento | Obrigatório (1 semente) | Complemento (5 sementes) |
| --- | --- | --- |
| 16 símbolos: Transformer / RNN / LSTM | 1,000 / 1,000 / 1,000 | 1,000 nas 5 sementes, para os três |
| 40 símbolos: Transformer / LSTM | 1,000 / 1,000 | 1,000 nas 5 sementes |
| 40 símbolos: RNN simples | 0,982 | média 0,848 (de 0,248 a 1,000) |
| M em posições não vistas | 0,2575 | média 0,277 (de 0,253 a 0,333) |

O complemento confirma e reforça a conclusão. Com 40 símbolos, a RNN simples não perde só um pouco de acurácia, porque numa das cinco sementes ela não aprendeu a tarefa e ficou no acaso (0,248), enquanto o Transformer e a LSTM acertaram tudo em todas. A vantagem do Transformer sobre a RNN simples em sequências longas é, portanto, também de estabilidade, e o empate com a LSTM se mantém. A falha nas posições não vistas também se repete em todas as sementes e em cada posição de 11 a 15, sempre perto de 0,25, o que mostra que o modelo não generaliza a regra para posições novas e que isso não é efeito da semente.
