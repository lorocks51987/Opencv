# Stand de Visão Computacional — ADS / UNIMAR ABERTA

Quatro experiências com webcam, OpenCV e MediaPipe. O visitante interage por gestos; o monitor usa o teclado para iniciar sessões, trocar câmeras e ajustar a apresentação.

## Instalação e abertura

Ambiente validado: **Windows, Python 3.10 de 64 bits**. Instale essa versão com o Python Launcher ou a opção de adicionar Python ao PATH.

1. Execute `INSTALAR_TUDO.bat`. Ele cria ou valida `.venv`, instala as versões de `requirements.txt` e verifica as APIs utilizadas.
2. Execute `INICIAR_STAND.bat`.
3. No menu, escolha com **↑ / ↓** e abra com **6 / Enter**. **2** alterna tela cheia, **0** mostra ajuda e **Esc** fecha.

Também é possível abrir diretamente:

| Arquivo | Experiência |
|---|---|
| `INICIAR_COBRINHA.bat` | Snake Donuts |
| `INICIAR_PINTOR.bat` | Pintor Virtual |
| `INICIAR_LIBRAS.bat` | Laboratório LIBRAS |
| `INICIAR_CONTADOR.bat` | Math Blitz |

O instalador preserva uma `.venv` incompatível e explica como substituí-la. O ambiente usa MediaPipe 0.10.21 e CVZone 1.6.1 para manter a API de mãos usada pelo código. Os pacotes OpenCV exigidos por essas dependências estão fixados na mesma versão.

## Atalhos comuns às quatro experiências

Use a fileira numérica superior ou o teclado numérico **com Num Lock ligado**. Os números ficam reservados para comandos, inclusive na entrada de nome do Pintor. Nenhuma letra é um atalho operacional.

| Tecla | Ação |
|---|---|
| **0** | Abrir / fechar a ajuda da experiência |
| **1** | Trocar para a próxima webcam disponível; mantém a atual se não encontrar outra |
| **2** | Alternar tela cheia / janela |
| **3** | Ligar / desligar o espelhamento |
| **4** | Reiniciar a sessão atual, sem apagar recordes ou calibrações salvas |
| **5** | Ligar / silenciar os efeitos sonoros; no Pintor não há efeitos sonoros |
| **6 / Enter** | Ação principal, conforme a tabela abaixo |
| **Esc** | Sair da experiência e voltar ao menu, se ela foi aberta pelo menu |
| **Tab** | Alternativa não alfabética para tela cheia |

A ajuda é uma sobreposição: **não pausa uma partida**. Fechar a janela também encerra o projeto e libera os recursos.

| Experiência | 4 — Reiniciar | 6 / Enter — Ação principal | Outros comandos |
|---|---|---|---|
| Snake | Nova partida | Jogar novamente após perder | Fechar e abrir a mão duas vezes após perder também reinicia |
| Pintor | Limpar a sessão e pedir novo nome | Entrar → salvar / QR → próximo visitante | Delete limpa o desenho; Backspace corrige o nome |
| LIBRAS | Zerar acertos e palavra; encerrar calibração | Inserir espaço / falar palavra no soletrador | 7 modo; 8 desfazer calibração; 9 habilitar calibração; V voz ligar/desligar; Backspace apaga letra; Delete limpa palavra |
| Math Blitz | Iniciar nova partida | Iniciar na tela de boas-vindas ou após o fim | Durante a partida, 6 não reinicia |

No menu, não há captura de webcam. Os comandos de câmera, espelho, sessão e áudio são aplicados dentro das experiências. A seleção por setas evita conflitar com **2 — tela cheia**.

## O que cada projeto entrega

### Snake Donuts

Guie a cobra com a ponta do indicador. Há suavização do movimento, crescimento, partículas, combos de até x5 e colisão com o corpo e fantasmas.

- **Donut:** pontos e crescimento.
- **Maçã:** invencibilidade temporária.
- **Poção:** reduz o comprimento da cobra.
- **Moeda:** pontos extras e aparecimento de um fantasma.
- **Recorde:** salva o maior resultado em `Snake_Donut/leaderboard.json`.

A partida termina por colisão, **não por um cronômetro de 60 segundos**. A interface exibe o melhor recorde; não oferece cadastro de nomes nem uma tela de ranking Top 5. Registros antigos existentes são preservados. Sem mão detectada, o movimento para; os efeitos temporizados continuam usando o relógio.

Correções da revisão: importação ausente de `sys`, leitura do retorno do CVZone, reinício dos estados, liberação dos recursos e troca de câmera sem ligar o rastro antigo à nova posição.

Melhorias futuras: ranking com nomes e duração opcional de rodada para organizar filas; movimento dos fantasmas independente da taxa de quadros; avaliação de colisão ao longo dos segmentos do corpo para movimentos muito rápidos.

### Pintor Virtual

Digite um nome opcional e pressione **6 / Enter**. Letras e espaços são aceitos; números continuam sendo controles do stand.

- **Indicador levantado:** desenhar.
- **Indicador + médio:** selecionar uma cor na barra superior.
- Mantenha os dois dedos sobre **Limpar** ou **QR Code** por aproximadamente **0,8 segundo** para confirmar esses botões.
- A borracha remove traços. **Delete** limpa a pintura; **6 / Enter** finaliza.
- O PNG combina **imagem da câmera, desenho, nome e moldura**. A foto do visitante aparece na arte.
- A tela final permanece por 30 segundos ou até **6 / Enter**. A sessão seguinte não invalida o token anterior.

As artes ficam em `virtual_painter/galeria_visitantes/`; nome, data e arquivo são registrados em `virtual_painter/leads_visitantes.csv`.

**QR local:** computador e celular precisam estar na mesma rede, com acesso entre dispositivos e liberação do servidor no firewall. O servidor tenta as portas 8080, 8000, 8888 e 9000. Redes de convidados com isolamento entre clientes podem impedir o download. O link dura **5 minutos**, mas só funciona enquanto o Pintor estiver aberto. A expiração do link não apaga o PNG. Sem rede utilizável, a interface informa que o arquivo ficou salvo no PC.

**Upload externo:** desativado por padrão. `upload_nuvem: true` envia a arte — inclusive imagem e nome — para `tmpfiles.org`. Ative somente se esse compartilhamento fizer parte da experiência combinada com os visitantes. Disponibilidade e retenção do serviço externo não são controladas por este projeto; o prazo local de 5 minutos não se aplica ao link externo. A integração externa não foi validada nesta revisão.

Correções da revisão: servidor iniciado apenas ao abrir o projeto, conferência da gravação do PNG, nomes de arquivo únicos, tratamento de falha de rede, isolamento do resultado de upload por arte e contraste da paleta clara.

Melhorias futuras: opção de salvar apenas o desenho, sem foto; confirmação visual de progresso dos botões por gesto; teste do QR em diferentes celulares na rede definitiva do evento.

### Laboratório LIBRAS 3D — IA Educacional Invariante

Sistema com **motor biomecânico tridimensional de 97 dimensões** (invariante a escala de mão, rotação 3D e translação), **reconhecimento temporal de sinais dinâmicos** ("OI", "OBRIGADO", "LEGAL", "J", "Z") e **síntese de voz em português (TTS)**.

- **Invariância Biométrica:** O extrator calcula ângulos de flexão pura das juntas, abdução interdigital e projeção no referencial local da palma. Funciona para a mão de qualquer visitante (crianças ou adultos), sem distorção por ângulo ou rotação da mão.
- **Sinais Dinâmicos com Rastro Neon:** Reconhece movimentos no ar como o aceno ("OI"), agradecimento ("OBRIGADO"), afirmativo ("LEGAL") e letras dinâmicas com gancho e zigue-zague ("J" e "Z"), desenhando um rastro luminoso holográfico no ar.
- **Acessibilidade Vocal (TTS):** Pressione **V** para ligar/desligar a síntese de voz em português. No soletrador, a IA fala cada letra adicionada e a palavra completa ao pressionar Enter.

Os três modos, alternados com **7**, são:

1. **Observar:** Câmera, rastro neon de movimento e indicação da pose ou sinal reconhecido.
2. **Desafio:** Sustentar por 1 segundo a pose ou sinal solicitado para pontuar.
3. **Soletrador:** Sustentar uma pose por 1 segundo para adicionar a letra à palavra. Pressione **Enter** para falar a palavra em voz alta. Pressione **Backspace** para apagar uma letra ou **Delete** para limpar.

A interface usa a **mão direita física** como convenção de operação do protótipo; isso não é uma regra geral de Libras. Se uma câmera virtual já fornecer imagem espelhada, ajuste `camera_ja_espelhada`.

O número exibido é uma **similaridade estimada**, não uma porcentagem de precisão medida. Iluminação, enquadramento, orientação da mão e calibração influenciam os resultados. A base existente tem 20 classes originais; não há cobertura completa validada de A–Z. Há referências sintéticas e amostras anteriores cuja qualidade não foi avaliada com participantes nesta revisão.

**Como calibrar sem conflitos de teclado:**

1. Pressione **9** para habilitar a calibração.
2. Mostre a mão direita e pressione a letra desejada, de **A a Z**, inclusive V, F, R, M e C.
3. Há 1 segundo para preparar a pose, seguido de 20 amostras espaçadas em pelo menos 0,1 segundo.
4. Aguarde a confirmação de gravação. Se a coleta não terminar em 12 segundos, ela é cancelada.
5. Pressione **9** novamente para sair da calibração. Trocar câmera, espelho ou modo cancela uma coleta em andamento.
6. **8** desfaz a última calibração concluída nesta sessão. São mantidos até 20 passos de desfazer em memória.

A partição `base_original` é preservada. Cada letra pode acumular até 50 amostras adicionais na partição `calibracoes`. A gravação usa arquivo temporário e substituição atômica; falhas retornam ao estado anterior em memória. Backups ficam em `libras/backups/` e `libras/libras_dataset.json.bak`. Um JSON inválido é informado como erro, sem ser sobrescrito por uma base sintética. **Não apague esses arquivos antes do evento.**

O efeito de censura por gesto permanece separado da soletração. O efeito de joinha anteriormente anunciado não está implementado nesta versão e não é prometido pela interface.

Correções da revisão: variável inexistente no modo de observação, conflito de V com câmera, confirmação falsa de gravação, sobrescrita de JSON inválido, repetição automática de letras, rejeição de coordenadas inválidas e comparação de poses sob espelhamento.

Melhorias prioritárias: revisar poses e dicas com uma pessoa fluente/profissional de Libras; calibrar com pessoas diferentes; medir confusões entre letras parecidas; acrescentar referências visuais verificadas; implementar análise temporal antes de anunciar letras com movimento. Datilologia é soletração pelo alfabeto manual, não tradução de uma língua inteira ([GoiásLibras](https://goiaslibras.educacao.go.gov.br/sinal/datilologia)).

### Math Blitz

Resolva as contas mostrando de **0 a 10 dedos**, com uma ou duas mãos. Use palmas voltadas à câmera e dedos para cima. Para zero, mostre um punho fechado; ausência de mão não vale como resposta.

A resposta precisa permanecer por 0,32 segundo. Após um acerto, altere a contagem ou retire a mão antes da próxima confirmação. Há combos de até x5, duração padrão de 45 segundos e recorde persistido em `finger_arcade/recorde_math.json`.

Correções da revisão: bloqueio de pontuação após o tempo terminar, sorteio incluindo zero, reinício dos estados e separação entre iniciar partida e espelhar câmera. Não há mais atalho de letra para apagar o recorde.

Melhorias futuras: validar contagem de polegares e mãos inclinadas com diferentes visitantes; níveis de dificuldade; uma pequena contagem regressiva antes de começar.

## Configuração e visual

`stand_config.json` é lido ao abrir cada experiência:

| Campo | Uso |
|---|---|
| `camera_index` | Índice preferido; tenta também 0, 1, 2 e 3 |
| `largura_desejada`, `altura_desejada` | Resolução solicitada à webcam |
| `espelhar_video` | Espelhamento inicial da visualização |
| `camera_ja_espelhada` | Corrigir identificação de mão física no LIBRAS para fontes já espelhadas |
| `audio_muted` | Iniciar com som silenciado |
| `duracao_math_s` | Duração do Math Blitz em segundos |
| `tela_cheia` | Abrir em tela cheia |
| `upload_nuvem` | Habilitar envio externo das artes do Pintor |

Mudanças feitas pelos atalhos valem para a sessão; não reescrevem o JSON. Campos antigos sem implementação foram removidos: cronômetro do Snake, retorno geral por inatividade, monitor e exibição opcional de FPS.

As experiências usam uma área lógica de **1280 × 720**, cartões escuros com acentos neon, rodapé e ajuda compartilhados. Imagens de outra proporção recebem faixas laterais/superiores para evitar distorção e cortes de interface. Não há promessa de 60 FPS: o desempenho depende da câmera e do computador.

## Verificação realizada e preparação do evento

Para repetir os testes automatizados:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

Os testes usam diretórios temporários, sem modificar o dataset ou os registros de visitantes. Cobrem controles, falha/troca de câmera simulada, fluxos dos quatro projetos com modelos reais e imagem sintética, persistência e desfazer de calibração, calibração da letra V pela interface, bloqueio de repetição no soletrador, itens/recorde do Snake e servidor HTTP/QR local. Imagens de revisão são geradas em `screenshots/` e não são versionadas.

Nesta máquina, a captura real respondeu no **índice 0**. A verificação de câmera e os testes automatizados **não medem a taxa de acerto dos gestos de pessoas**, nem comprovam o download pela rede do evento.

Antes de abrir o stand:

- Em cada projeto, confira 1/2/3/4/5/6/Esc; teste troca com duas câmeras conectadas.
- No LIBRAS, valide as poses com uma pessoa fluente, calibre as letras escolhidas e teste nomes com letras repetidas.
- No Math Blitz, teste zero, polegares, duas mãos, respostas rápidas e fim do cronômetro.
- No Pintor, faça uma arte, baixe-a por um celular real e confirme a troca de visitante. Explique que a imagem da câmera é salva na arte.
- Teste enquadramento, contraste e legibilidade no monitor do stand; faça uma sessão prolongada para observar estabilidade e aquecimento.

A lógica de lateralidade do MediaPipe pressupõe entrada espelhada; a aplicação considera essa convenção e a opção da câmera virtual ([documentação do MediaPipe Hands](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/hands.md)).
