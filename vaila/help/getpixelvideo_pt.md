# Guia do Usuário - Pixel Coordinate Tool (getpixelvideo.py)

## Introdução

A ferramenta Pixel Coordinate Tool (getpixelvideo.py) é uma ferramenta abrangente de anotação de vídeo que permite marcar e salvar coordenadas de pixels em quadros de vídeo. Desenvolvida pelo Prof. Dr. Paulo R. P. Santiago, esta ferramenta oferece recursos avançados incluindo zoom para anotações precisas, redimensionamento dinâmico da janela, navegação entre quadros, suporte a múltiplos formatos CSV e capacidades avançadas de visualização de dados.

**Versão:** 0.4.19  
**Data:** 28 de Maio de 2026  
**Atualizado:** 07 de Dezembro de 2026  
**Autores:** Prof. Dr. Paulo R. P. Santiago, Rafael L. M. Monteiro  
**Projeto:** *vailá* - Multimodal Toolbox

## Principais Recursos

- **Suporte Multi-formato:** Carregar e visualizar formatos MediaPipe, YOLO tracking e vailá padrão
- **Visualização Avançada:** Figuras de palitos para MediaPipe, caixas delimitadoras para YOLO tracking
- **Marcação Flexível:** Múltiplos modos de marcadores para diferentes necessidades de anotação
- **Modo Labeling:** Criar anotações de caixas delimitadoras para datasets de Machine Learning
- **Exportação de Datasets:** Exportar datasets estruturados (train/val/test) com imagens e anotações JSON
- **Dataset YOLO-pose (F9):** Exportar os marcadores clicados como dataset Ultralytics pose (`data.yaml` com `kpt_shape`, splits train/val/test); anexar vários vídeos com F7 + F8
- **Zoom & Navegação:** Capacidades completas de zoom com navegação quadro a quadro
- **Modo Persistência:** Visualizar trilhas de marcadores através de múltiplos quadros
- **Auto-detecção:** Detectar automaticamente formato CSV ou seleção manual
- **Documentação Abrangente:** Arquivo de ajuda HTML com instruções detalhadas

## Requisitos

- **Python 3.12+**
- **OpenCV (cv2):** Processamento de vídeo
- **pygame-ce:** Interface gráfica e visualização (`import pygame`)
- **Pandas:** Manipulação de dados CSV
- **NumPy:** Operações numéricas
- **Tkinter:** Diálogos de arquivo (geralmente incluído com Python)

### Instalação

No repositório vailá (recomendado):

```bash
uv sync
uv run vaila/getpixelvideo.py
```

Dependências avulsas:

```bash
pip install opencv-python pygame-ce pandas numpy
```

## Começando

1. **Execute o script:** `uv run vaila/getpixelvideo.py` (ou `python vaila/getpixelvideo.py` se o ambiente já estiver configurado)
2. **Selecione a mídia:** Um seletor de arquivo — vídeo, imagem parada (png, jpg, jpeg, bmp, tif, tiff, webp) ou qualquer quadro de uma pasta dessas imagens. O tipo é detectado automaticamente. JPEG, TIFF e WebP com orientação EXIF abrem na orientação da galeria.
3. **Carregue dados existentes:** Use o botão 'Load' na interface para carregar keypoints (opcional)
4. **Selecione formato:** Se carregando dados, escolha o formato CSV:
   - **Auto-detectar (recomendado):** Detecta automaticamente o formato
   - **Formato MediaPipe:** Para dados de landmarks com visualização de stick figure
   - **Formato YOLO tracking:** Para dados de tracking com visualização de bounding box
   - **Formato vailá padrão:** Para dados de coordenadas padrão
5. **Navegue e anote:** Use a interface para navegar, fazer zoom e editar marcadores (**TAB** / **SHIFT+TAB**, **Ctrl+G** para saltar para um keypoint pelo número; botão **Del Range** apaga um ou mais marcadores por lista/intervalo; botão **Swap Range** troca pares de marcadores em um intervalo de quadros)
6. **Salve resultados:** Salve os dados anotados em formato CSV

## Interface

A interface da ferramenta consiste em:

- **Área de visualização do vídeo** (seção superior) com capacidades de zoom e pan
- **Painel de controle** (seção inferior) com:
  - Informações do quadro atual
  - Slider para navegar entre quadros
  - Botões para functions main (Carregar, Salvar, Ajuda, 1 Line, Persistência, Sequencial)
  - Controles de visualização específicos do formato

## Formatos de Arquivo Suportados

### Formato MediaPipe

Usado para dados de estimação de pose e detecção de landmarks.

**Formato:** `frame, landmark_0_x, landmark_0_y, landmark_0_z, landmark_1_x, landmark_1_y, landmark_1_z, ...`

**Exemplo:**

```csv
frame,landmark_0_x,landmark_0_y,landmark_0_z,landmark_1_x,landmark_1_y,landmark_1_z
0,100.5,200.3,0.0,150.2,250.1,0.0
1,105.2,205.1,0.0,155.3,255.2,0.0
```

**Visualização:** Figuras de palitos com landmarks conectados por lines

### Formato YOLO Tracking

Usado para dados de tracking e detecção de objetos.

**Formato:** `Frame, Tracker ID, Label, X_min, Y_min, X_max, Y_max, Confidence, Color_R, Color_G, Color_B`

**Exemplo:**

```csv
Frame,Tracker ID,Label,X_min,Y_min,X_max,Y_max,Confidence,Color_R,Color_G,Color_B
0,1,person,100,200,200,300,0.9,255,0,0
0,2,person,300,400,400,500,0.8,0,255,0
```

**Visualização:** Caixas delimitadoras com labels e IDs de tracker

### Formato vailá Padrão

Formato de coordenadas padrão usado pela toolbox vailá.

**Formato:** `frame, p1_x, p1_y, p2_x, p2_y, p3_x, p3_y, ...`

**Exemplo:**

```csv
frame,p1_x,p1_y,p2_x,p2_y
0,100.5,200.3,150.2,250.1
1,105.2,205.1,155.3,255.2
```

**Visualização:** Marcadores pontuais com IDs

## Modos de Marcação

### Modo Normal (padrão)

- Cada clique seleciona e atualiza o marcador atualmente selecionado
- Navegue entre marcadores usando TAB
- Cada marcador mantém seu ID em todos os quadros
- **Caso de uso:** Rastrear pontos específicos através dos quadros
- **Ativação:** Modo padrão ao iniciar

### Modo 1 Line (tecla C)

Uma linha de CSV com os pontos `p0 … pN`, na ordem dos cliques, em quaisquer
quadros. É o arquivo de pixels de uma calibração DLT2D / DLT3D (`dlt2d.py`,
`dlt3d.py`): o `pN` do arquivo `.ref2d` / `.ref3d` é o mesmo ponto.

- **Ativação:** tecla **C**, ou o botão **Mode** até aparecer `Mode: 1-line`. Para
  editar, ligue o **INSERT** (`Ctrl+I`).
- **Clique esquerdo** adiciona o próximo ponto. A linha de status mostra o que o
  próximo clique grava (`click = p4`).
- **Clique direito** (ou **R**) remove o **último** ponto; clique de novo para
  refazê-lo. Outro clique direito remove o anterior, e assim por diante. `Ctrl+Z`
  desfaz.
- **TAB** / **SHIFT+TAB** selecionam um ponto da linha, em qualquer quadro. Com um
  ponto selecionado, o clique esquerdo **recoloca** esse ponto (o número não muda)
  e o clique direito o remove, deixando a posição vazia para o próximo clique. Mais
  um **TAB** depois do último ponto volta para "o próximo clique adiciona um ponto".
- **A** adiciona um ponto vazio: um ponto do arquivo de referência que não aparece
  no vídeo mantém o número (em branco no CSV).
- Todos os pontos aparecem em todos os quadros: **verde** quando foi clicado no
  quadro que está na tela, **anel ciano** quando é de outro quadro ou de outro vídeo.

#### Uma linha de calibração a partir de vários vídeos

Com a câmera parada e o objeto de calibração mudando de lugar entre as gravações
(um poste em cada canto, uma estrutura deslocada ao longo da pista), cada posição
pode ser um vídeo:

1. Abra o primeiro vídeo, pressione **C** e clique os pontos dele.
2. Pressione **F8** e escolha o próximo vídeo. Com `Mode: 1-line` ligado, os pontos
   vão junto (anéis cianos) e o próximo clique continua a numeração.
3. Repita para cada vídeo e use **Save** (ou **ESC**) no último.

O arquivo é salvo ao lado do vídeo aberto naquele momento, como
`{nome_do_video}_markers_1_line.csv`, com um `{nome_do_video}_markers_1_line.toml`
que lista o vídeo e o quadro de cada ponto. Para começar uma linha nova no próximo
vídeo, saia do modo 1 Line (**C**) antes do **F8**. Para continuar depois uma linha
já salva: **Load** no CSV, ou `--one-line CSV` na linha de comando.

### REF3D: montar a calibração DLT3D (botão **REF3D**, Shift+R)

Monta os pontos 3D de controle (`.ref3d`) a partir das medidas do objeto de
calibração, mostra cada ponto na hora de clicar e salva juntos os pixels, o `.ref3d`
e o `.dlt3d`. O `.dlt3d` já é o final: mesmo formato e equações do **Make DLT3D**
(`dlt3d.py`), resolvido com os seus cliques exatos (o CSV guarda pixels inteiros, então
um Make DLT3D depois difere em menos de 1 px), então vá direto ao **Rec3D**. Também é a opção **4** do **CALIB**. Detalhes:
[ref3d_builder.md](ref3d_builder.md). **Guia ilustrado passo a passo** (eixos,
gabaritos com a ordem dos pontos, tela, conferência da câmera):
[ref3d_guide_pt.md](ref3d_guide_pt.md); com o REF3D ligado, **F1** ou o botão **Guide**
do painel abre o guia no navegador.

![Calibração REF3D em seis passos](images/ref3d/workflow_pt.svg)

1. **Ctrl+I** (INSERT) e depois **REF3D**. Carregue as medidas de um arquivo de
   template, ou digite-as (Enter mantém o valor mostrado):
   - **Arquivo de template** (o jeito rápido): **N** grava o `ref3d_template.toml` na
     pasta do vídeo (seções de poste, caixa e triedro, com comentários) e o abre no
     editor; escolha o `kind`, preencha e salve. A tabela opcional `[videos]` liga cada
     clipe ao canto no chão, e os cliques vão para os pontos daquele canto. Depois,
     REF3D + **Enter** carrega (**T** é o padrão). Veja
     [o template](ref3d_guide_pt.md#as-medidas-ficam-num-arquivo-de-template).
   - **1 Caixa**: X x Y x Z e marcas em cada eixo (pontos das arestas).
   - **2 Poste/bastão**: alturas das marcas (`0, 0.5, 1`) e onde ele fica:
     `rect X x Y` (os 4 cantos, ordem 0,0 / X,0 / 0,Y / X,Y) ou `x,y; x,y; ...`.
   - **3 Triedro**: marcas das hastes X (lateral), Y (frente) e Z (para cima) e onde
     fica a origem (como o poste). Ordem: origem, marcas de X, de Y, de Z.
   - **L**: carregar um `.ref3d` existente.
2. Clique os pontos na ordem mostrada (ou no canto nomeado para este vídeo em
   `[videos]`): o painel à direita lista os pontos, desenha o objeto em 3D com o
   próximo ponto piscando, e a linha de status diz
   `click = p5 pos3 · mark 1 m (0, 5, 1)`. Clique direito remove o último ponto, **A**
   deixa vazio um ponto que não aparece, TAB ou um clique numa linha do painel
   seleciona um ponto para recolocar. **Hide panel** (no alto do painel) deixa só uma
   aba pequena com a contagem e o veredito da câmera; clique nela para mostrar o painel.
   O desenho segue a regra da mão direita: X para a direita, Y para longe, Z para cima
   (X × Y = Z).
3. A partir de 6 pontos fora de um mesmo plano, o DLT3D é calculado a cada clique:
   um anel mostra onde cada ponto 3D cai (verde = o clique confere, vermelho = longe;
   rosa `pN?` = pontos ainda por clicar) e o painel mostra o erro e **fx / fy**. Uma
   câmera real tem fx ≈ fy; **NOT A REAL CAMERA** quer dizer que uma medida do objeto
   (ou um clique) está errada. O erro sozinho não mostra isso: os 11 parâmetros
   absorvem uma medida errada.
4. Se o objeto está em outro vídeo, **F8** / **Add video**: os pontos vão junto
   (ou abra aquele clipe com entrada em `[videos]` e clique só o canto dele).
5. **Save** (ou ESC) grava ao lado do vídeo na tela: `<video>_markers_1_line.csv`
   (+ `.toml`), `<video>_markers_1_line.ref3d`, `<video>_markers_1_line.template.toml`
   e `<video>_markers_1_line.dlt3d`. Arquivos que já existem são copiados antes para
   `.vaila_markers_history/`. Com câmera real o aviso diz "ready for Rec3D": não
   precisa rodar o **Make DLT3D**.

### Modo Sequencial (tecla S)

- Cada clique cria um novo marcador com IDs incrementais
- Não é necessário selecionar marcadores primeiro
- Disponível apenas no modo Normal
- **Caso de uso:** Anotação rápida de múltiplos pontos
- **Ativação:** Pressione tecla S para alternar
- **Comportamento:** Incremento automático de ID para cada novo marcador

### Modo de Labeling (tecla L)

- Desenha caixas delimitadoras (bounding boxes) em frames de vídeo
- Cria datasets para treinamento de detecção de objetos (formato YOLO/COCO)
- **Caso de uso:** Criação de datasets para Machine Learning
- **Ativação:** Pressione tecla L ou clique no botão "Labeling"
- **Comportamento:**
  - Clique e arraste para desenhar caixas delimitadoras
  - Pressione Z ou Clique com Botão Direito para remover a última caixa no frame atual
  - Pressione N para renomear o label do objeto atual
  - F5: Salvar projeto e exportar dataset (cria `dataset_YYYYMMDD_HHMMSS/` ou anexa se dataset carregado via F7)
  - F6: Carregar projeto de labeling (JSON)
  - F7: Carregar pasta do dataset (próximo F5 anexa; multi-vídeo)
  - F8: Abrir outro vídeo sem fechar o app (mantém dataset)
  - Botão Salvar ou F5 exporta dataset estruturado (train/val/test)
- **Exportação:** Gera estrutura de pastas com imagens e anotações JSON

### Exportação de dataset pose (YOLO-pose) — **F9**

Para gerar dataset de **keypoints / pose** (ex.: campo de futebol com 32 pontos), não só detecção por bbox:

- **Quando:** Com marcadores em pelo menos um quadro (fluxo normal de marcadores; o modo Labeling **não** precisa estar ativo).
- **F9:** Cria `pose_dataset_YYYYMMDD_HHMMSS/` ao lado do vídeo com `train|val|test/{images,labels}/`, `classes.txt` e `data.yaml` (inclui `kpt_shape: [Nkp, 3]` e `flip_idx`).
- **Multi-vídeo / anexar:** **F7** (Dataset) escolhe o `data.yaml` de um dataset existente; **F8** abre o próximo vídeo; anote e **F9** de novo — ficheiros prefixados com `<nome_video>_`. Se o `data.yaml` já tiver `kpt_shape` (ex.: 32), esse **Nkp** é mantido.
- **CLI:** `uv run vaila/getpixelvideo.py -f VIDEO.mp4 --dataset /caminho/do/dataset_pose` define a pasta de anexo antes do **F9**.
- **Nome da classe:** Usa a mesma string de classe do labeling de bbox (`current_label`; renomear com **N** no modo Labeling), padrão `object`.
- **BBox por quadro:** Se existir bbox desenhada no modo Labeling, usa-se a **primeira**; senão, bbox ajustada aos keypoints visíveis (com margem).
- **JSON de projeto:** `<nome_video>_pose_project.json` no dataset guarda os marcadores brutos para reedição.

### Modo AI Track (Tecla T / Botão AI Track) — v0.3.137

Rastreamento semi-automático de alta performance baseado em Correlação Cruzada Normalizada (NCC), refinamento sub-pixel parabólico, prioris espaciais gaussianas 2D, predição de velocidade por filtro de Kalman e discriminador de aparência online com embeddings semânticos opcionais PyTorch ResNet50 (2048-D).

1. **Treinamento Online JIT (Just-In-Time) e Checkpoints Persistentes:**
   - **Como aprende:** Ao marcar um ponto manualmente ou ajustar uma âncora, o modelo executa `update_from_correction()` e `retrain_online_model()` instantaneamente em tempo de execução.
   - **Onde é salvo:** O modelo online é persistido em formato comprimido NumPy (`.npz`) na pasta de modelos do AI Track que você escolhe, um arquivo por espaço de features (veja **Rede do AI Track (Net)** abaixo):
     ```text
     <pasta>/ai_tracker/discriminators/discriminator_<perfil>__<chave>.npz
     ```
     (`<chave>` é `classic`, ou `<backbone>-<sha8>` com Deep. Sem pasta escolhida, usa-se a antiga `vaila/models/ai_tracker/`.)
   - **Transfer Learning (Entre Sessões):** Ao ativar o AI Track, o checkpoint anterior é carregado automaticamente. O retreinamento online calcula uma média ponderada pelo número cumulativo de amostras (`_live_n_samples`), acumulando o aprendizado entre vídeos e sessões sem esquecimento catastrófico.
   - **Diretório Ignorado no Git:** A pasta `vaila/models/ai_tracker/` está configurada no `.gitignore` para que redes pessoais e pesos pesados nunca sejam comitados ao repositório público.
   - **Rede Neural Profunda (ResNet50 e variantes):** O botão `Track AI Deep NN` ativa embeddings semânticos. Os pesos ficam em `vaila/models/ai_tracker/` (`resnet50_imagenet.pth`, etc.). Se faltar, a GUI pergunta: **1 = buscar** arquivo `.pth`/`.pt` ou **2 = baixar** pesos oficiais limpos nessa pasta (não usa `~/.cache/torch` como destino permanente).

2. **Controles e Atalhos:**
   - **Clique Esquerdo:** No botão `AI Track`, ativa/desativa o rastreamento. Quando ativo, pressione **Espaço** para reproduzir e rastrear em tempo real. Segure `←`/`→` para avançar quadro a quadro e `↑`/`↓` para saltos rápidos.
   - **Shift+Clique (ou Shift+T):** Rastreamento bidirecional completo em lote com suavização RTS entre quadros-chave manuais.
   - **Clique Direito (ou Ctrl+T):** Abre a caixa de configuração TOML do Track AI (janelas de busca, taxa de aprendizado, limiares).
   - **Preservação do Ground Truth:** Quadros já marcados manualmente nunca são sobrescritos pelo rastreador automático; ao passar por eles, o sistema usa as coordenadas como âncora de verdade de solo e retreina o modelo.

### Rede do AI Track (Net) — v0.4.19

A rede do AI Track é o que o rastreador aprende com os seus cliques: pequenos discriminadores (`.npz`) e, depois de um retreino, um backbone ajustado (`.pth`). Ela fica numa pasta que você escolhe, fora do *vailá*, então reinstalar o *vailá* não a perde. O guia completo, com todos os comandos, está em [ai_tracker_models](ai_tracker_models.md) (em inglês).

- **Pasta.** `--ai-models PASTA`; senão a variável `VAILA_AI_MODELS_HOME`; senão `~/.vaila/ai_models.json`; senão a antiga `vaila/models/ai_tracker/` (sem cópia fora do *vailá*). Na primeira vez que o AI Track grava e não há pasta escolhida, uma janela pergunta uma vez (sugestão `~/vaila_ai_models`). Cancelar mantém o lugar antigo e a pergunta volta na próxima sessão. Dentro dela: `ai_tracker/discriminators/`, `backbones/`, `samples/`, `history/` (até 10 versões anteriores de cada arquivo), `logs/` e `manifest.json`. Os checkpoints antigos são copiados para lá, nunca movidos.
- **Uma rede por espaço de features.** Deep desligado (`classic`, 808 valores) e Deep ligado (`<backbone>-<sha8>`) têm arquivos próprios. Antes desta mudança, uma sessão com Deep desligado podia sobrescrever o checkpoint do Deep.
- **Quando é salva.** Ao desligar o AI Track, ao salvar (`Ctrl+S`), ao fechar a janela ou trocar de vídeo, e antes de abrir a janela do Net, mesmo com o AI Track ainda ligado. Uma sessão em que você não marcou nenhum ponto à mão não grava nada.
- **Amostras.** Só os pontos que você clica com o AI Track ligado são guardados (um recorte e um recorte de contexto ao redor de cada um) para o retreino. São recortes de pessoas do seu vídeo: ficam na sua pasta e nunca são enviados.
- **Botão Net** (barra de ferramentas, logo depois de **AI Track** e **Deep**). Abre a janela *AI Track network* (`uv run --no-sync python -m vaila.ai_tracker_hub gui`). Botões: **Change folder...** (trocar pasta), **Open folder** (abrir pasta), **Download from Hugging Face** (baixar), **Use a local folder...** (usar uma pasta local), **Retrain (GPU)** (retreinar), **Send to Hugging Face...** (enviar), **Restore previous version...** (restaurar versão anterior) e **Refresh** (atualizar). Cada ação imprime no terminal o comando equivalente (`>>`).
- **Retreino.** Ajusta o último estágio do backbone com as suas amostras e refaz os discriminadores com as features do rastreador ao vivo (`python -m vaila.ai_tracker_train --from-samples <pasta>/ai_tracker --mode both --device auto`). Vídeos separados para validação decidem: o novo backbone só é ativado se a AUC nesses vídeos não cair. A GPU só é usada com pelo menos 3 GiB livres. Veja [ai_tracker_train](ai_tracker_train.md).
- **Hugging Face.** Baixar não exige login (repositório público, padrão `paulosantiago/vaila-ai-tracker`, ou `--repo` / `VAILA_AI_MODELS_REPO`); cada arquivo é conferido por sha256 antes de ser instalado, e o arquivo que ele substitui vai para `history/`. Enviar exige `uv run --no-sync hf auth login` (ou `HF_TOKEN`), lista os arquivos e pede confirmação. Só vão `manifest.json`, um cartão do modelo, os discriminadores e os backbones ajustados ativos; nunca `samples/`, `history/`, `logs/` nem os pesos oficiais do ImageNet. Os arquivos são substituídos no lugar, e o histórico do Hugging Face guarda as versões antigas (`--revision`). O envio real ainda não foi testado.

### Medidas na imagem (tecla Q) e Kick Measure

A tecla **Q** (botão **QMeas**) liga as medidas na imagem do `quickmeasure` (veja [quickmeasure.md](quickmeasure.md)): calibre primeiro, depois as teclas **1** distância, **2** área, **3** ângulo, **4** velocidade, **5** aceleração e **6** nível. **S** salva a sessão em `processed_quickmeasure_<data_hora>/` com os CSVs e um relatório HTML.

**Calibração quadro a quadro (`*_frames.dlt3d` / `*_frames.dlt2d`).** A pasta de saída do SAM 3 da câmera (`processed_sam3dinov3_*/<stem>/`) guarda `<stem>_frames.dlt3d` (a câmera de **todos** os quadros, `frame,L1..L11`), `<stem>_frames.dlt2d` (a homografia do plano do campo de cada quadro, `frame,L1..L8`), `<stem>_frames_cameras.csv` (`frame,source,...`, origem = `dlt3d` / `solved` / `tracked` / `approximate`) e um resumo `.json`. Carregado no getpixelvideo, o vídeo fica calibrado em metros do campo em **qualquer** quadro (teclas **1**-**6**, alturas com **7**), então dá para medir à mão também.

- **Automático** (só quando a sessão ainda não tem calibração; mensagem no terminal + o comando que repete): `--kick-run`; **Load Tracking CSV** de um arquivo da pasta do SAM 3; abrir um vídeo quando existe `<pasta do vídeo>/kick_analysis_*/work/<stem>/sam3dinov3/processed_sam3dinov3_*/<stem>/<stem>_frames.dlt3d` (rodada mais nova primeiro) ou o arquivo está ao lado do vídeo.
- **Manual**: **CALIB** (Shift+Q), resposta **L**, escolha o `*_frames.dlt3d` (camera3d) ou `*_frames.dlt2d`; ou `uv run --no-sync vaila/getpixelvideo.py -f VIDEO --calib-frames ARQUIVO`. O `.dlt3d` precisa ter uma linha por quadro do vídeo; senão a carga para com um erro claro.
- Uma linha no canto inferior esquerdo diz o arquivo; nos quadros com câmera `approximate` (copiada de outro quadro) vira um aviso laranja (EN/PT): meça com cautela ali.

**Kick Measure: abrir uma pasta `kick_analysis` e medir em metros.** Abra uma pasta `kick_analysis_*` do FreeKiki e meça no vídeo dela, em **qualquer** quadro, em metros do campo, com o resultado na hora. Abra com **Tpl:** e a resposta **K**, com o botão **Measure kick** do FreeKiki, ou pelo terminal:

```bash
uv run --no-sync vaila/getpixelvideo.py --kick-run PASTA -f VIDEO      # -f é opcional
uv run --no-sync vaila/freekiki.py kick-measure PASTA [--camera reference|other]
```

A câmera de cada quadro (o DLT3D do pipeline, ou uma câmera resolvida com centro óptico fixo, ou uma *rastreada* pelo movimento da imagem, ou uma cópia *aproximada* do quadro mais próximo) vira uma calibração `camera3d`, então as teclas **1**-**6** já dão metros reais. O mouse mostra `Real: (x, y) m` (`[approx. camera]` em quadro aproximado).

**As medidas acompanham o gramado quando a câmera se move.** Com essa calibração `camera3d`, os pontos de uma medida são desenhados onde aquele lugar do campo está no quadro que você está vendo, e não no pixel em que você clicou: um ponto inicial clicado no quadro 0 continua no mesmo lugar do gramado no quadro 92, e a linha acompanha o campo. Um lugar que saiu da imagem ganha um marcador na borda, com uma pequena seta apontando para ele e o rótulo `P1 · q0` (número do ponto e quadro do clique, a partir de 0 como no CSV; o `Frame: 1/93` da tela conta a partir de 1). Vale para distância, área, ângulo, velocidade, aceleração, arco e altura; `level` (nível), plano da linha, linha de altura, evento e giro ficam no pixel clicado. Os valores e os CSVs não mudam (cada ponto já usava a câmera do seu próprio quadro), e as outras calibrações (linha, plano, REF3D, DLT2D) desenham como antes. Veja o [Quick Measure](quickmeasure.md#measures-anchored-on-the-pitch-moving-camera).

**O carregamento mostra só a calibração**: as linhas do campo reprojetadas no vídeo, verdes num quadro com DLT3D, amarelas num quadro resolvido, ciano num quadro rastreado, laranja num quadro aproximado. O resto se liga no **painel por passos** encaixado à direita (recolha com ▶, reabra pela aba na borda direita; **Kick SAM** abre uma pasta com o vídeo já aberto):

1. **Calib**: quadros por fonte de calibração, a fonte deste quadro, **Linhas do campo** ligado/desligado.
2. **Camad.**: **Caixas**, **Pose 2D**, **Bola**, **Rótulos**; filtros por papel (todos / batedor / goleiro / time A / time B / árbitro / marcados); a lista de pessoas com caixas de seleção (um clique num jogador no vídeo o seleciona). **Bola → marcador p0 (editar / AI Track)** põe a trilha da bola no p0 só quando você aperta.
3. **Métr.**: escolha uma pessoa e uma métrica (velocidade no campo, distância até a bola ou até outra pessoa, altura de um ponto do corpo, altura do salto, velocidade de um ponto do corpo), **+ Adicionar métrica**; o valor agora / máx aparece no painel e acima do jogador. A unidade de velocidade tem 3 estados (**m/s e km/h juntos**, **m/s**, **km/h**; padrão: os dois): o botão **Spd** da barra e os botões do passo 3 são um só controle. Define como as velocidades aparecem no painel, nos rótulos e no HUD do modo 8 — os CSV ficam em m/s. **Medir à mão** inicia os modos do Quick Measure abaixo.
4. **Export**: C3D para o mkvis3d, BVH + script do Blender, CSV de métricas ou tudo, em `<kick_analysis>/processed_kickmeasure_<data_hora>/`; o terminal imprime o comando equivalente `python -m vaila.kick_measure ... --export-scene ...`.

Teclas, no MEASURE (`Q`):

| Tecla | Medida |
|-------|--------|
| **7** | Altura: 2 cliques no mesmo quadro, base no gramado e depois o topo |
| **8** | Plano da linha: 2 cliques no gramado (chute, chegada) e depois um clique por posição da bola: distância ao longo da linha `s`, altura `z`, velocidade e aceleração |
| **9** | Evento: 2 cliques, cada um no seu quadro: duração, velocidade média, taxa de quadros |
| **0** | Giro: clique a mesma marca da bola em cada quadro em que ela aparece: voltas, rps, rpm |
| **,** | Arco / curva: 3 ou mais cliques: comprimento, raio, ângulo, flecha |
| **.** | Linha de altura: 1 clique no plano do **8**: uma guia naquela altura sobre o vídeo |

Uma câmera vê a bola ao longo de um raio, então cada altura pressupõe um plano (o plano vertical pela base no **7**, o plano da linha no **8**) e mostra o seu ± (2 m de erro lateral no **8**). Descrição completa do painel por passos, das métricas, da exportação, dos limites e dos arquivos gravados: [kick_measure_pt.md](kick_measure_pt.md) ([English](kick_measure.md)).

## Comandos do Teclado

### Navegação de Vídeo

| Tecla               | Ação                             |
| ------------------- | -------------------------------- |
| **Espaço**          | Reproduzir/Pausar                |
| **→**               | Próximo quadro (quando pausado)  |
| **←**               | Quadro anterior (quando pausado) |
| **↑**               | Avançar rápido (quando pausado)  |
| **↓**               | Retroceder (quando pausado)      |
| **Arrastar slider inferior** | Pular para quadro específico |
| **SHIFT+→** / **SHIFT+←** | Próximo/anterior quadro com marcadores visíveis (wrap) |
| **Faixa timeline de marcadores** (acima do slider) | **Clique** ou **arrastar**: saltar; **verde** = trechos com marcadores; **dourado** = quadro atual; com marcadores na coluna, encaixa num deles (meio do grupo) |

### Zoom e Pan

| Tecla              | Ação                |
| ------------------ | ------------------- |
| **+**              | Aumentar zoom       |
| **-**              | Diminuir zoom       |
| **Roda do Mouse**  | Zoom in/out         |
| **Clique do Meio** | Habilitar pan/mover |

### Gerenciamento de Marcadores

| Tecla               | Ação                                     |
| ------------------- | ---------------------------------------- |
| **Clique Esquerdo** | Adicionar/atualizar marcador no slot **selecionado** |
| **Clique Direito**  | Remover marcador **selecionado** no quadro atual (vai ao anterior). No modo **1 Line**: remove o ponto selecionado ou, sem seleção, o **último** |
| **TAB**             | Próximo marcador no quadro atual         |
| **SHIFT+TAB**       | Marcador anterior no quadro atual        |
| **Ctrl+G**          | Go KP — saltar para um keypoint pelo número |
| **DELETE**          | Excluir marcador selecionado (igual a **R**) |
| **A**               | Adicionar novo marcador vazio ao arquivo |
| **R**               | Remover marcador **selecionado** no quadro atual (igual ao clique direito) |
| **D**               | Excluir **TODOS** os marcadores do **quadro atual** (INSERT). No modo 1 Line: os pontos clicados neste quadro |

### Velocidade de Reprodução

| Tecla | Ação                                                       |
| ----- | ----------------------------------------------------------- |
| **]** | Aumentar velocidade (dobra: 1× → 2× → 4× … máx. 16×)     |
| **[** | Diminuir velocidade (metade: 1× → 0.5× → 0.25× … mín. 0.0625×) |

A velocidade atual é exibida no canto superior direito da janela. Ela volta a 1× ao reabrir um vídeo.

### Controles de Modo

| Tecla           | Ação                                                       |
| --------------- | ---------------------------------------------------------- |
| **C**           | Alternar modo "1 Line"                                     |
| **O** ou **S**  | Alternar modo Sequencial (apenas no modo Normal)          |
| **P**           | Alternar modo Persistência                                |
| **7** / **8** / **9** / **0** / **,** / **.** | No MEASURE com uma pasta Kick Measure (`--kick-run`): altura / plano da linha / evento / giro / arco / linha de altura (veja [kick_measure_pt.md](kick_measure_pt.md)) |
| **L**           | Alternar modo Labeling (Bounding Boxes)                    |
| **G**           | Alternar Guia (overlay visual do template; `V` alterna mapa FIFA) |
| **FIFA** / **K** | Carregar/criar **TOML FIFA** ao lado do vídeo (`n_keypoints`, `start`, `base`) |
| **T** / **AI Track** | Alternar rastreamento AI ao vivo (Shift+T rastreio em lote RTS; acende em **verde brilhante** ativo) |
| **Ctrl+T** / **Cfg** | Abrir diálogo TOML do AI Track (janelas, lr, salto de navegação, pesos) |
| **Ctrl+W** / **Alt+W** | Selecionar pesos ResNet-50 do AI Track (local `ai_tracker/`, diretório customizado, Hub) |
| **W**           | Abrir diálogo de Swap de Marcadores (troca por intervalo) |
| **Z**           | Remover última caixa delimitadora (modo Labeling)          |
| **N**           | Renomear label do objeto (Apenas Modo Labeling)            |
| **F5**          | Salvar Projeto e exportar dataset (Apenas Modo Labeling)  |
| **F6**          | Carregar Projeto de Labeling (JSON) (Apenas Modo Labeling) |
| **F7**          | Carregar pasta do dataset – próximo Save anexa (Modo Labeling) |
| **F8** / **Open** | Abrir outro vídeo (mantém dataset; não precisa fechar o app). Com o modo 1 Line ligado, o botão vira **Add video** e os pontos vão junto |
| **Shift+R** / **REF3D** | Construtor de REF3D: `.ref3d` com as medidas do objeto, clique os pontos, o Save grava `.ref3d` + `.dlt3d` |
| **F9**          | Exportar dataset YOLO-pose a partir dos marcadores (ver seção acima) |
| **Ctrl+E**      | Salvar ML: escolher split, exportar dataset PNG + `all_labels/` |
| **1**           | Diminuir quadros de persistência                           |
| **2**           | Aumentar quadros de persistência                           |
| **3**           | Alternar persistência completa                             |
| **T** / **AI Track** | Alternar rastreamento AI Track (Shift+Clique / Shift+T executa rastreamento batch e suavização RTS) |
| **Track AI Deep NN** | Alternar embeddings semânticos profundos ResNet50 (2048-D) |
| **Track AI Shape** | Alternar formato de rastreamento (`Ponto` / `Círculo` / `Caixa`) |
| **Ctrl+T** / **Cfg** | Abrir cartão de configuração TOML do Track AI |

### Operações de Arquivo (botões e teclas)

| Tecla | Ação                                                |
| ----- | --------------------------------------------------- |
| **H** | Mostrar diálogo de ajuda                            |
| **?** | Abrir **documentação HTML** no navegador (`vaila/help/getpixelvideo.html`) |
| **Salvar/Carregar** | Use os botões do painel inferior (sem tecla dedicada) |

### Outros

| Tecla   | Ação          |
| ------- | ------------- |
| **ESC** | Salvar e sair |

## Visualização de Dados

### Visualização MediaPipe

Ao carregar dados MediaPipe, a ferramenta exibe figuras de palitos:

- **Landmarks:** Pontos vermelhos para cada ponto detectado
- **Conexões:** Linhas verdes conectando landmarks relacionados
- **Estrutura de Pose:** Pose corporal completa com cabeça, braços, torso e pernas

### Visualização YOLO Tracking

Ao carregar dados YOLO tracking, a ferramenta exibe caixas delimitadoras:

- **Caixas Delimitadoras:** Retângulos coloridos ao redor de objetos detectados
- **Labels:** Classe do objeto e ID do tracker exibidos
- **Cores:** Cores únicas para diferentes IDs de tracker
- **Confiança:** Valores de confiança de detecção mostrados

### Visualização vailá Padrão

Visualização padrão de marcadores pontuais:

- **Marcadores:** Círculos verdes para cada ponto
- **Números:** IDs dos marcadores exibidos ao lado dos pontos
- **Seleção:** Destaque laranja para marcador selecionado

## Modo de Persistência

O modo de persistência mostra marcadores de quadros anteriores, criando um "rastro" visual:

- **P:** Habilita/desabilita persistência
- **1:** Diminui o número de quadros exibidos
- **2:** Aumenta o número de quadros exibidos
- **3:** Alterna entre modos de persistência (desabilitado → completo → limitado)

**Recursos:**

- Trilhas desvanecidas mostram movimento dos marcadores
- Número configurável de quadros para exibir
- Feedback visual para trajetórias dos marcadores

## Modo de Labeling (Bounding Boxes)

O modo de labeling permite criar anotações de caixas delimitadoras para treinamento de modelos de detecção de objetos.

**Como usar:**

1. **Ativar:** Pressione a tecla **L** ou clique no botão "Labeling" (ficha verde quando ativo)
2. **Desenhar caixas:** Clique e arraste no vídeo para desenhar caixas delimitadoras
3. **Editar:** Pressione **Z** para remover a última caixa no frame atual
4. **Exportar:** Clique no botão "Save" ou pressione **ESC** para exportar o dataset

**Exportação do Dataset:**
Ao salvar no modo labeling, o sistema cria uma estrutura de dataset organizada:

- **train/** (70% dos frames anotados)
  - `images/` - Imagens dos frames
  - `labels/` - Anotações JSON
- **val/** (20% dos frames anotados)
  - `images/` - Imagens dos frames
  - `labels/` - Anotações JSON
- **test/** (10% dos frames anotados)
  - `images/` - Imagens dos frames
  - `labels/` - Anotações JSON

**Formato JSON:**
Cada arquivo JSON contém:

- `image`: Nome do arquivo de imagem
- `width`: Largura do vídeo original
- `height`: Altura do vídeo original
- `annotations`: Array de caixas delimitadoras com campos:
  - `x`: Coordenada X (pixel)
  - `y`: Coordenada Y (pixel)
  - `w`: Largura (pixel)
  - `h`: Altura (pixel)
  - `label`: Classe do objeto (padrão: "object")

**Recursos:**

- Caixas delimitadoras são salvas por frame
- Visualização em tempo real durante o desenho
- Divisão automática train/val/test (70/20/10)
- Dataset pronto para uso em frameworks de ML (YOLO, COCO, etc.)

## Salvando e Carregando

### Opções de Salvamento

#### Salvamento Padrão (tecla S)

- **Formato:** `frame, p1_x, p1_y, p2_x, p2_y, ...`
- **Arquivo:** `{nome_do_video}_markers.csv`
- **Localização:** Mesmo diretório do arquivo de vídeo

#### Salvamento 1 Line

- **Formato:** uma linha, `frame, p0_x, p0_y, p1_x, p1_y, ...`, em pixels inteiros;
  um ponto vazio fica em branco. `frame` é o quadro do primeiro ponto (começa em 0).
- **Arquivo:** `{nome_do_video}_markers_1_line.csv`, ao lado do vídeo aberto na hora
  de salvar.
- **Acompanha:** `{nome_do_video}_markers_1_line.toml`, com o vídeo e o quadro em que
  cada ponto foi clicado e o x/y exato. O **Load** usa esse arquivo para trazer os
  pontos de volta como estavam; se o CSV foi editado à mão depois, vale o CSV.
- **Uso:** arquivo de pixels para `dlt2d.py` / `dlt3d.py`; também caminhos e contornos.

#### Salvamento Sequencial

- **Formato:** `frame, p1_x, p1_y, p2_x, p2_y, ...`
- **Arquivo:** `{nome_do_video}_markers_sequential.csv`
- **Uso:** Para anotações de múltiplos pontos

#### Salvamento Labeling (Modo de Caixas Delimitadoras)

- **Formato:** Dataset estruturado com imagens e anotações JSON
- **Diretório:** Novo: `dataset_YYYYMMDD_HHMMSS/` (mesma pasta do vídeo). Para reutilizar: F7 → selecione o `data.yaml` existente → próximo F5 anexa.
- **Estrutura:** train/val/test com images/ e labels/
- **Uso:** Para criação de datasets de Machine Learning (detecção de objetos)
- **Ativação:** Salvar quando o modo Labeling estiver ativo (F5). Use F8 para abrir outro vídeo sem fechar o app.

#### Salvamento pose (YOLO-pose) — **F9**

- **Formato:** Labels YOLO-pose Ultralytics (`.txt` por imagem: `cls cx cy w h` + `kp_x kp_y v` × Nkp)
- **Diretório:** Novo: `pose_dataset_YYYYMMDD_HHMMSS/` ao lado do vídeo; anexar: **F7** ou `--dataset` antes do **F9**
- **Estrutura:** Mesmos splits (`train/val/test`, `images/`, `labels/`), mais `data.yaml` com `kpt_shape` e `names`
- **Uso:** Retreino de redes de pose (ex.: keypoints do campo)
- **Ativação:** **F9** com pelo menos um quadro com marcadores

### Carregando Coordenadas

- Clique no botão **Carregar** a qualquer momento
- **Auto-detecção:** Detecta automaticamente formato CSV
- **Seleção manual:** Escolha formato manualmente se necessário

## Recursos Avançados

### Auto-detecção

A ferramenta detecta automaticamente formato CSV baseado na estrutura das colunas:

- **MediaPipe:** Detecta 'landmark' nos nomes das colunas
- **YOLO:** Detecta colunas 'Frame', 'Tracker ID', 'X_min'
- **vailá:** Detecta padrão 'frame' e 'p' nas colunas

### Backup e Recuperação

Sistema de backup integrado para segurança dos dados:

- **Backup:** Pressione B para criar backup
- **Recarregar:** Pressione L para recarregar do arquivo
- **Auto-backup:** Backups automáticos antes de operações importantes

### Acesso à Documentação

- **Ajuda Rápida:** Pressione H para ajuda no aplicativo
- **Documentação Completa:** Pressione D no diálogo de ajuda para documentação HTML completa
- **Documentação HTML:** `vaila/help/getpixelvideo_pt.html` (PT) e `vaila/help/getpixelvideo.html` (EN)

## Dicas e Melhores Práticas

1. **Use o modo Sequencial** quando quiser criar múltiplos marcadores sem se preocupar com seleção
2. **Use o modo 1 Line** para traçar contornos ou caminhos em um único quadro
3. **Backups automáticos** são criados com timestamps para evitar perda de dados
4. **Use zoom** para maior precisão ao marcar coordenadas
5. **A tecla A** é útil para adicionar marcadores vazios que podem ser preenchidos posteriormente
6. **O modo persistência** é ótimo para visualizar padrões de movimento
7. **Auto-detecção** funciona melhor com arquivos CSV formatados corretamente
8. **Faça backup regularmente** usando a tecla B para evitar perda de dados

## Solução de Problemas

### Problemas Comuns

#### Vídeo Não Carrega

- Verifique se o arquivo de vídeo está corrompido
- Certifique-se de que o formato de vídeo é suportado (MP4, AVI, MOV, MKV)
- Verifique se o caminho do arquivo não contém caracteres especiais

#### Formato CSV Não Detectado

- Verifique se a estrutura do arquivo CSV corresponde ao formato esperado
- Use seleção manual de formato se a auto-detecção falhar
- Verifique se o arquivo CSV não está corrompido

#### Problemas de Performance

- Reduza a resolução do vídeo para melhor performance
- Feche outros aplicativos para liberar memória
- Use níveis menores de zoom para vídeos grandes

#### Problemas de Visualização

- Certifique-se de que os dados CSV estão no formato correto
- Verifique se os valores de coordenadas estão dentro das dimensões do vídeo
- Verifique as conexões de landmarks para dados MediaPipe

### Mensagens de Erro

| Erro                        | Solução                                             |
| --------------------------- | --------------------------------------------------- |
| "Error opening video file"  | Verifique formato do vídeo e integridade do arquivo |
| "No keypoint file selected" | Selecione um arquivo CSV válido ou comece do zero   |
| "Unknown format"            | Use seleção manual de formato                       |
| "Error loading coordinates" | Verifique formato e estrutura do arquivo CSV        |

## Suporte e Documentação

- **Ajuda no Aplicativo:** Pressione H para ajuda rápida
- **Documentação Completa:** Pressione D no diálogo de ajuda para documentação HTML completa
- **Documentação HTML:** `vaila/help/getpixelvideo_pt.html` (PT) / `vaila/help/getpixelvideo.html` (EN)
- **Repositório do Projeto:** https://github.com/paulopreto/vaila-multimodaltoolbox

## Histórico de Versões

### Versão 0.4.19 (7 de Dezembro de 2026) — Velocidade em m/s e km/h juntas, com um botão

- Novo botão **Spd** na barra de ferramentas (linha de cima, logo depois do **FPS**; sempre presente, com ou sem um run Kick). Cada clique vai **m/s · km/h → m/s → km/h → m/s · km/h** (padrão: os dois). O rodapé diz o novo estado e o terminal imprime `>> vaila/getpixelvideo: speed unit -> ...`.
- Os valores de velocidade (selos de velocidade / aceleração do Quick Measure, métricas do Kick no painel e sobre os jogadores, velocidade da bola, HUD do modo 8) mostram **as duas unidades** (`11.2 m/s (40.3 km/h)`) ou a escolhida. Os botões de unidade do passo 3 do painel Kick (agora três) e o botão da barra são o mesmo estado.
- `--speed-unit {both,m/s,km/h}` abre naquele estado; ele sobrevive ao **F8** (abrir outro vídeo).
- Valores guardados, o CSV de resultados e todas as exportações continuam em **m/s**.

### Versão 0.4.19 (6 de Dezembro de 2026) — Kick Measure: velocidade da bola, DLT própria, export 3D

- Painel Kick: a bola é um **ator** (a linha **BOLA** acima da lista de pessoas, ou um clique na bola no vídeo). Velocidade, **Posição no campo** (x, y m) e distância até uma pessoa funcionam para ela, com posição em **todos** os quadros (os quadros de voo que o `ball_3d.csv` deixa vazios vêm da trilha de pixels, marcados com `~`). Com a bola como ator ativo, um clique no vídeo a posiciona (marcador p0) e as métricas e a exportação acompanham.

- Painel Kick, passo 3: métrica **Velocidade da bola** (sem pessoa, escrita ao lado da bola) e **Trilha da bola → plano**, que põe toda a trilha da bola no plano da linha do modo `8` (s, z, velocidade 3D e aceleração sem um clique por quadro).
- Painel Kick, passo 1: **Carregar DLT2D / DLT3D...** carrega um `.dlt3d` / `.dlt2d` de câmera fixa (uma linha) ou por quadro para as medidas livres; **Voltar à câmera do run** desfaz.
- Exportação: sem pasta `<stem>_3d_*` no run, usa a mais nova ao lado do vídeo ou pede a pasta; uma exportação que falha não deixa mais uma pasta `processed_kickmeasure_*` vazia.

### Versão 0.4.19 (4 de Dezembro de 2026) — A barra de quadros chega ao último quadro; nome do arquivo e FPS no título

- O título da janela agora começa com o **nome do arquivo de vídeo e o seu FPS**: `vailá getpixelvideo — clip.mp4 · 29.97 fps — Update: … Version: …`. A pasta não aparece; uma pasta de imagens mostra o próprio nome. O título acompanha o FPS que você define com **I** e continua ao redimensionar a janela.
- A barra de quadros (slider) leva o quadro 0 ao extremo esquerdo e o **último quadro ao extremo direito**. Antes, o último quadro era desenhado em `(N − 1) / N` da barra, então o botão parava um quadro antes do fim (num vídeo de 44 quadros em uma barra de 2352 px, 54 px antes). O botão, o clique, o arraste e a faixa de marcadores acima da barra usam o mesmo mapa. O Play e a numeração dos quadros não mudam.

### Versão 0.4.19 (23 de Novembro de 2026) — Kick Measure

- `--kick-run PASTA`, **Tpl: → K** e **Kick SAM** abrem uma pasta `kick_analysis_*` do FreeKiki: uma calibração `camera3d` por quadro, e só as linhas do campo são desenhadas; um painel por passos (Calib, Camadas, Métricas, Export) liga caixas, pose, bola e rótulos, mede por pessoa e exporta para o mkvis3d e o Blender. Mouse com `Real: (x, y) m`.
- Teclas do MEASURE **7** altura, **8** plano da linha (com `s`, `z`, velocidade e aceleração na barra de baixo), **9** tempo de evento, **0** giro da bola, **,** arco / curva, **.** linha de altura. Veja [kick_measure_pt.md](kick_measure_pt.md).
- A ajuda **H** lista as teclas novas em inglês e português.

### Versão 0.4.19 (16 de Novembro de 2026) — Template REF3D `[videos]` e padrões mais claros

- Template em branco do REF3D (**N**) explica cada chave nos comentários; o poste padrão
  é `marks = [0, 0.25, 0.5, 0.75, 1]` em `rect = [1.4, 5]`.
- Tabela opcional `[videos]`: `"arquivo.mp4" = [x, y]` (uma posição no chão do
  poste/triedro). Com REF3D + **T**, os cliques daquele vídeo vão para os pontos daquele
  canto, não para o p0.
- O guia ilustrado e a ajuda do REF3D builder documentam a tabela e os dois fluxos com
  vários vídeos (`[videos]` vs ordem da lista + F8).
- O **Save** do REF3D já gravava o `.dlt3d`; o aviso na tela e o terminal agora dizem que ele
  é o final ("ready for Rec3D"; mesmo formato e equações do **Make DLT3D**), então esse
  passo não se repete.

### Versão 0.4.18 (15 de Novembro de 2026) — Modo 1 Line: clique direito e uma linha a partir de vários vídeos

- **UI:** com o modo 1 Line ligado e pontos para levar, o botão F8 da barra passa a
  **Add video** (antes **Next video**).
- **Correção:** no modo 1 Line o clique direito não removia o último ponto. Removia
  o primeiro ponto do quadro, continuava desenhando esse ponto e deixava a coluna
  dele em branco no CSV. Agora remove o último ponto (ou o selecionado com TAB) e o
  próximo clique reaproveita o número.
- **Correção:** salvar no modo 1 Line sem nenhum ponto fechava a janela com erro.
- **Novo:** com o modo 1 Line ligado, o **F8** / **Add video** leva os pontos para
  outro vídeo, e uma linha de calibração pode ser clicada em vários vídeos;
  `--one-line CSV` abre um vídeo com os pontos de uma linha já salva. Pontos de
  outros quadros ou vídeos aparecem como anéis cianos. O salvamento também grava um
  `.toml` com o vídeo e o quadro de cada ponto.
- O TAB percorre todos os pontos da linha; com um ponto selecionado, o clique o recoloca.
- A ajuda citava o arquivo errado no salvamento 1 Line.
- **Novo: construtor de REF3D** (botão **REF3D**, Shift+R, opção 4 do CALIB):
  gabarito caixa, poste ou triedro com as suas medidas, painel lateral com os pontos
  e desenho 3D, DLT3D calculado a cada clique com a projeção de cada ponto e a
  conferência fx / fy, e o Save gravando `.ref3d`, pixels e `.dlt3d` juntos
  (`vaila/ref3d_builder.py`, também pela linha de comando).
- **Novo:** botão **Open** (F8) na barra para abrir outro vídeo; ajuda **H** refeita:
  passos "o que fazer agora" para o modo atual, tecla / botão / descrição em colunas,
  inglês e português (**L**), teclas numéricas vão para a seção; cada botão da barra
  mostra o que faz e a tecla quando o mouse passa por cima.
- **Correção:** Ctrl+M não abria o seletor de modelo do AI Track (a tecla M pegava antes).
- Painel do REF3D: botão **Hide panel** / **Show panel**; o desenho 3D agora segue a
  regra da mão direita (X × Y = Z; antes X e Y estavam trocados).
- Guia ilustrado da calibração REF3D (`ref3d_guide_pt.html`, PT e EN) com desenhos
  esquemáticos; **F1** com o REF3D ligado, ou o botão **Guide** do painel, abre o guia.
- Medidas do REF3D num arquivo de template: **N** grava o `ref3d_template.toml` ao lado do
  vídeo e o abre no editor, **T** (Enter) carrega; CLI `--new-template` /
  `--template-file`.
- Os outros recursos adicionados depois da 0.4.8 estão descritos na página em inglês.

### Versão 0.3.46 (10 de Junho de 2026)

- **Help atualizado:** adicionadas teclas `[` / `]` para controle de velocidade de reprodução em toda a documentação; corrigidas descrições das teclas `R`/`D` (ambas removem o marcador **selecionado** no quadro atual); adicionado `W` (diálogo de Swap), `Ctrl+G` (Go KP) e `Ctrl+E` (Save ML) ao guide de teclas.

### Versão 0.3.45 (22 de Maio de 2026)

- **Correção de Rotação**: Corrigida a distorção da proporção de aspecto (aspect ratio) para vídeos verticais/retrato gravados em smartphones ao verificar as tags de rotação em `get_precise_video_metadata`.

### Versão 0.5.0 (Abril de 2026)

- **F9 — exportação de dataset YOLO-pose** a partir dos marcadores (train/val/test, `data.yaml` com `kpt_shape` e `flip_idx`)
- Anexo multi-vídeo via **F7** + **F8**; CLI **`--dataset`**
- Ficheiro `<nome_video>_pose_project.json` por exportação
- Ajuda in-app (H) atualizada (pose + F9)

### Versão 0.3.0 (Janeiro de 2026)

- Adicionado Modo de Labeling (Bounding Boxes) para criação de datasets de Machine Learning
- Implementada exportação de datasets estruturados (train/val/test)
- Nome do dataset: novos exports usam `dataset_YYYYMMDD_HHMMSS/`; use F7 para carregar um existente e anexar (multi-vídeo)
- Adicionado F8: Abrir outro vídeo sem fechar o app (mantém dataset; carrega project se existir)
- Adicionado botão "Labeling" na interface
- Melhorado help dialog com instruções detalhadas do modo labeling
- **Melhorias:**
  - F5/F6: Salvar/Carregar Projeto de Labeling. F7: Carregar pasta do dataset (próximo Save anexa). F8: Abrir outro vídeo.
  - Adicionada habilidade de Renomear labels de objetos (tecla N)
  - Adicionado Scroll no Diálogo de Ajuda
  - Compatibilidade Linux: browser de ficheiros em pygame para Dataset/Abrir vídeo (sem Tkinter)

### Versão 0.0.8 (27 de Julho de 2025)

- Adicionado suporte para múltiplos formatos CSV (MediaPipe, YOLO tracking, vailá padrão)
- Implementada auto-detecção de formato CSV
- Adicionada visualização para figuras de palitos MediaPipe e caixas delimitadoras YOLO
- Criada documentação HTML abrangente
- Adicionado acesso rápido à documentação completa via tecla 'D'
- Melhorado diálogo de ajuda com informações de formato
- Aprimorado tratamento de erros e feedback do usuário

### Versões Anteriores

- Versão 0.0.7: Funcionalidade básica com zoom e modos de marcadores
- Versão 0.0.6: Implementação inicial com navegação de vídeo
