# ProTεuS · Otimização com algoritmos genéticos

[English](Readme_EN.md)

Explore como uma população evolui em busca do mínimo de Rastrigin, Ackley, Sphere, Easom ou McCormick. O painel local permite acompanhar o gráfico 3D, comparar curvas de convergência e exportar resultados em CSV.

## Como executar

Use Python 3.10 ou superior com pip e um navegador moderno. O único pacote externo necessário é o NumPy.

```bash
git clone --branch proteus-dashboard https://github.com/Ravenz23/pin-ga-optimization.git
cd pin-ga-optimization
```

**Windows** — Abra `Iniciar.cmd` na pasta do projeto. Ele prepara o ambiente virtual, instala o NumPy se necessário e inicia o servidor. A primeira instalação requer internet.

**Instalação manual** — Crie o ambiente, ative-o com o comando do seu sistema e execute o programa. Use `python3` para criar o ambiente se necessário.

```bash
python -m venv .venv
```

| Sistema / System | Comando / Command |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows CMD | `.venv\Scripts\activate.bat` |
| Linux / macOS | `source .venv/bin/activate` |

```bash
python -m pip install -r requirements.txt
python src/main.py
```

## Primeiro experimento

O painel abre no navegador local e roda um exemplo de Rastrigin. Selecione funções, ajuste os parâmetros e clique em Executar. A taxa de mutação é indicada em porcentagem. O gráfico mostra o melhor fitness de cada geração. As estatísticas usam apenas testes concluídos. Exporte o CSV antes de iniciar outra execução ou recarregar a página. Para encerrar o servidor, pressione Ctrl+C no terminal.

## População 3D

O painel mostra os indivíduos em rosa e o melhor da geração com um losango amarelo. Arraste para girar, use a roda para ampliar e Shift + arraste para mover. Passe o mouse sobre um ponto para consultar as coordenadas e o fitness. O botão π amplia a região do mínimo de Easom.

Escolha o ritmo livre ou limite a execução a 8 ou 25 gerações por segundo. O tempo informado exclui as pausas de ritmo. Use a barra para rever a população inicial (geração 0) e as gerações seguintes. O botão de reprodução controla a visualização. Clique em **Ao vivo** para voltar à execução atual.

Com uma variável, o painel mostra uma curva. Com duas, a altura é o fitness. Acima de duas, a superfície usa as duas primeiras variáveis e fixa as demais em zero. O destaque do melhor indivíduo sempre usa o fitness real. Os marcadores são desenhados sobre a superfície para que os vales não ocultem indivíduos.

Em experimentos grandes, o histórico 3D guarda gerações espaçadas, com o intervalo indicado no painel. O gráfico de convergência e o CSV mantêm o fitness de todas as gerações concluídas. O histórico 3D fica na memória da página.

## Execução e desempenho

Marque **Iniciar pausado** para inspecionar a geração zero. **Pausar** aguarda o fim da geração atual. **+1 geração** calcula uma geração em cada teste ativo e atualiza a população 3D. **Retomar** continua no ritmo escolhido. **Interromper** encerra o experimento. A barra abaixo do gráfico permite rever dados já calculados. O botão de lua ou sol alterna o tema e salva a preferência no navegador.

O painel usa o NumPy para calcular a população em lote. Cada teste tem um gerador aleatório independente. O seletor manual limita a concorrência a oito tarefas, respeitando o número de testes e a capacidade detectada. Esse limite não representa uma porcentagem de CPU. As funções selecionadas são executadas em sequência.

A tabela e o CSV mostram o tempo de evolução do grupo de testes, excluindo inicialização, pausas, transmissão e desenho do gráfico. Testes executados juntos compartilham esse tempo. As funções originais em Python continuam disponíveis para uso direto.

### Benchmark automático da CPU

Na primeira abertura, o painel calibra o modo **Automático**. Abra **Perfil da CPU** para consultar os resultados ou escolher **Recalibrar CPU**. Para obter medições mais estáveis, evite outras tarefas intensivas durante o benchmark. Cancelar uma nova calibração preserva a anterior. Sem perfil válido, o programa usa a regra anterior de uma tarefa para cargas pequenas e até quatro para cargas maiores.

O benchmark usa o mesmo algoritmo vetorizado da simulação, com Rastrigin e mutação de 10%. Mede cinco combinações de população e dimensões (100 × 2, 3.000 × 2, 1.000 × 8, 500 × 60 e 1.500 × 80). Após aquecimento, compara de uma a oito tarefas conforme os processadores disponíveis. Usa a mediana de três rodadas em ordem embaralhada. As barras mostram a soma das gerações processadas por segundo pelos testes paralelos, sem desenho, transmissão ou espera pelo ritmo selecionado.

O modo automático usa o cenário mais próximo pelo número de valores na população e pelas dimensões. Estima o tempo dos grupos completos de testes e do grupo final menor. Entre as opções até 5% acima do menor tempo estimado, usa a de menor paralelismo. O resultado é uma estimativa para outras funções e configurações.

O perfil local em `.proteus/cpu.json` é ignorado pelo Git. O programa repete a calibração se o arquivo estiver ausente, inválido ou incompatível com o processador, a contagem de processadores lógicos, a plataforma ou as versões do Python, NumPy ou benchmark.

## Testes

Com o ambiente virtual ativo, execute na raiz do projeto.

```bash
python -m unittest discover -s tests -v
```

## Créditos

Projeto da equipe ProTεuS. Esta [fork](https://github.com/Ravenz23/pin-ga-optimization) deriva do [repositório original](https://github.com/xLowZ/pin-ga-optimization).

- [@xLowZ](https://github.com/xLowZ)
- [@Ravenz23](https://github.com/Ravenz23)
- [@Mattheug](https://github.com/Mattheug)

[Licença MIT](Licence)
