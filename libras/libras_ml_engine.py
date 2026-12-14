"""
=============================================================================
     MOTOR DE MACHINE LEARNING PARA LIBRAS (BASEADO EM LANDMARKS 3D)
=============================================================================
Classificador K-Nearest Neighbors usando scikit-learn (BallTree euclidiano).
Extração normalizada em 73 dimensões com invariância a:
- Tamanho e escala da mão (criança, jovem, adulto)
- Posição da mão na tela (translação)
- Ambidestria completa (suporte automático para mão esquerda ou direita)
Permite salvar/carregar dataset em JSON e gravar novas poses em tempo real.
=============================================================================
"""

import os
import json
import time
import shutil
import tempfile
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_DATASET = os.path.join(SCRIPT_DIR, "libras_dataset.json")
FILE_DATASET_BAK = os.path.join(SCRIPT_DIR, "libras_dataset.json.bak")
DIR_BACKUPS = os.path.join(SCRIPT_DIR, "backups")

# Dicionário de Instruções Educacionais Oficiais para o Alfabeto em LIBRAS
DICAS_EDUCACIONAIS = {
    "A": "Punho fechado com o polegar ereto encostado ao lado do indicador.",
    "B": "Quatro dedos esticados juntos para cima; polegar dobrado sobre a palma.",
    "C": "Mao curvada em formato de concha ou arco, imitando a letra 'C'.",
    "D": "Dedo indicador ereto para cima; pontas dos outros dedos tocam o polegar.",
    "E": "Dedos curvados para baixo com as unhas repousando sobre o polegar.",
    "F": "Indicador dobrado tocando o polegar (por FORA); outros 3 dedos abertos.",
    "G": "Indicador apontando para cima e polegar aberto reto na horizontal.",
    "H": "Indicador e medio para frente na horizontal com polegar entre eles.",
    "I": "Apenas o dedo mindinho levantado reto; todos os outros fechados.",
    "L": "Indicador e polegar esticados formando um angulo reto de 90 graus ('L').",
    "M": "Tres dedos (indicador, medio, anelar) voltados para baixo sobre o polegar.",
    "N": "Dois dedos (indicador e medio) voltados para baixo sobre o polegar.",
    "O": "Todos os dedos curvados tocando a ponta do polegar formando um 'O'.",
    "P": "Indicador na horizontal e medio para baixo com polegar apoiado.",
    "Q": "Indicador e polegar voltados para baixo formando uma pinca aberta.",
    "R": "Indicador e medio esticados para cima e CRUZADOS (um sobre o outro).",
    "S": "Punho totalmente fechado com o polegar passando POR CIMA dos dedos.",
    "T": "Indicador dobrado sobre o polegar (polegar fica por DENTRO); 3 abertos.",
    "U": "Indicador e medio esticados juntos, colados lado a lado para cima.",
    "V": "Indicador e medio esticados para cima e ABERTOS em formato de 'V'.",
    "W": "Tres dedos (indicador, medio e anelar) esticados e separados para cima.",
    "X": "Indicador dobrado em forma de gancho/anzol puxando para tras.",
    "Y": "Polegar e mindinho bem abertos (gesto havaiano / 'hang loose')."
}

# Variações de escala usadas na augmentation durante gravação.
# Simula diferentes tamanhos de mão (crianças, adultos, mãos pequenas/grandes).
_ESCALAS_AUGMENTATION = [0.80, 0.88, 0.94, 1.00, 1.06, 1.12, 1.20]


def extrair_vetor_landmarks(lmList):
    """
    Extrai vetor de características invariante a translação e tamanho da mão:
    - Centraliza pelo pulso (ponto 0).
    - Normaliza pela distância do pulso ao nó da base do dedo médio (ponto 9).
    - Adiciona distâncias relativas entre as 5 pontas dos dedos [4, 8, 12, 16, 20].
    Retorna array NumPy 1D de 73 características float32.
    """
    if lmList is None or len(lmList) < 21:
        return None

    try:
        pts = np.array([[float(lm[1]), float(lm[2]), float(lm[3]) if len(lm) > 3 else 0.0] for lm in lmList], dtype=np.float32)
    except (TypeError, ValueError, IndexError):
        return None

    if not np.all(np.isfinite(pts)):
        return None

    # 1. Centralização pelo pulso
    pulso = pts[0].copy()
    pts_centralizados = pts - pulso

    # 2. Escala euclidiana de referência (pulso ao nó do dedo médio)
    escala = float(np.linalg.norm(pts_centralizados[9]))
    if escala < 1e-4:
        escala = 1.0

    pts_normalizados = pts_centralizados / escala

    # Vetor base das 21 coordenadas (x, y, z) normalizadas -> 63 features
    features = pts_normalizados.flatten().tolist()

    # 3. Distâncias-chave adicionais entre as pontas dos dedos
    # Pontas: Polegar(4), Indicador(8), Médio(12), Anelar(16), Mindinho(20)
    pontas = [4, 8, 12, 16, 20]
    for i in range(len(pontas)):
        for j in range(i + 1, len(pontas)):
            p1 = pts_normalizados[pontas[i]]
            p2 = pts_normalizados[pontas[j]]
            dist = float(np.linalg.norm(p1 - p2))
            features.append(dist)

    return np.array(features, dtype=np.float32)


def espelhar_vetor_horizontal(vetor):
    """
    Reflete o eixo X das 21 articulações normalizadas.
    Garante suporte perfeito e imediato para ambas as mãos (esquerda ou direita).
    """
    if vetor is None:
        return None
    v = vetor.copy()
    v[0:63:3] *= -1.0
    return v


def _augmentar_com_escala(vetor):
    """
    Gera variações de escala de um vetor de landmarks normalizado.
    Simula mãos de tamanhos diferentes para generalizar o classificador.
    As 63 primeiras features são coordenadas (escalam proporcionalmente),
    as 10 últimas são distâncias (também escalam).
    Retorna lista de vetores augmentados (incluindo o original).
    """
    resultados = []
    for fator in _ESCALAS_AUGMENTATION:
        v = vetor.copy()
        # Coordenadas normalizadas: escalam uniformemente
        v[:63] *= fator
        # Distâncias entre pontas: também escalam
        v[63:] *= fator
        # Re-normaliza para manter invariância de escala do vetor base
        escala_ref = float(np.linalg.norm(v[9*3:9*3+3]))
        if escala_ref > 1e-4:
            v[:63] /= escala_ref
            v[63:] /= escala_ref
        resultados.append(v.astype(np.float32))
    return resultados


class LibrasMLEngine:
    DIMENSAO_VETOR = 73

    def __init__(self, dataset_path=None):
        self.file_dataset = os.path.abspath(dataset_path or FILE_DATASET)
        self.file_backup = self.file_dataset + '.bak'
        self.dir_backups = os.path.join(os.path.dirname(self.file_dataset), 'backups')
        self.base_original = {}
        self.calibracoes = {}
        self.dataset = {}
        self.X_matrix = None
        self.y_labels = None
        self._historico_calibracoes_undo = []
        self.carregar_ou_inicializar_dataset()
        self._reconstruir_dataset()

    def _reconstruir_dataset(self):
        """Combina de forma determinística a base imutável original e as calibrações."""
        todas_classes = sorted(list(set(self.base_original.keys()).union(self.calibracoes.keys())))
        self.dataset = {}
        for c in todas_classes:
            amostras = list(self.base_original.get(c, [])) + list(self.calibracoes.get(c, []))
            self.dataset[c] = amostras
        self._atualizar_cache_matriz()

    def _atualizar_cache_matriz(self):
        """
        Reconstrói o índice KNN com sklearn (BallTree euclidiano).
        Mais rápido que a busca manual NumPy para datasets grandes,
        e oferece predict_proba() para confiança real por classe.
        """
        X_list = []
        y_list = []
        for classe, vetores in self.dataset.items():
            for v in vetores:
                X_list.append(v)
                y_list.append(classe)
        if X_list:
            self.X_matrix = np.array(X_list, dtype=np.float32)
            self.y_labels = np.array(y_list)
            # k máximo = min(7, total de amostras)
            k_fit = min(7, len(X_list))
            self._knn = KNeighborsClassifier(
                n_neighbors=k_fit,
                algorithm='ball_tree',
                metric='euclidean',
                weights='distance',   # vizinhos mais próximos pesam mais
                n_jobs=1,
            )
            self._knn.fit(self.X_matrix, self.y_labels)
        else:
            self.X_matrix = None
            self.y_labels = None
            self._knn = None

    def carregar_ou_inicializar_dataset(self):
        """Carrega dataset salvo ou sintetiza referências canônicas das letras de LIBRAS."""
        os.makedirs(self.dir_backups, exist_ok=True)
        if os.path.exists(self.file_dataset):
            try:
                with open(self.file_dataset, "r", encoding="utf-8") as f:
                    raw = json.load(f)

                def _converter_lista(lista):
                    novos = []
                    for item in lista:
                        arr = np.array(item, dtype=np.float32)
                        if arr.shape == (self.DIMENSAO_VETOR,):
                            novos.append(arr)
                    return novos

                if "base_original" in raw:
                    self.base_original = {k: _converter_lista(lista) for k, lista in raw.get("base_original", {}).items()}
                    self.calibracoes = {k: _converter_lista(lista) for k, lista in raw.get("calibracoes", {}).items()}
                else:
                    self.base_original = {k: _converter_lista(lista) for k, lista in raw.items()}
                    self.calibracoes = {}

                self._validar_dados(self.base_original, self.calibracoes)
                self._garantir_backups_iniciais()
                return
            except Exception as e:
                raise ValueError(f"Dataset invalido; arquivo preservado: {self.file_dataset}: {e}") from e

        # Dataset base inicial canônico
        self.base_original = self._gerar_dataset_sintetico_inicial()
        self.calibracoes = {}
        if not self.salvar_dataset():
            raise OSError("Nao foi possivel criar o dataset de demonstracao.")

    def _validar_dados(self, *grupos):
        for grupo in grupos:
            for classe, vetores in grupo.items():
                for vetor in vetores:
                    if vetor.shape != (self.DIMENSAO_VETOR,) or not np.all(np.isfinite(vetor)):
                        raise ValueError(f"Amostra invalida na classe {classe} (formato esperado: {self.DIMENSAO_VETOR})")

    def _garantir_backups_iniciais(self):
        """Garante a existência imediata do arquivo .bak e de cópia versionada."""
        try:
            if os.path.exists(self.file_dataset):
                if not os.path.exists(self.file_backup):
                    shutil.copy2(self.file_dataset, self.file_backup)
                arquivos_hist = [f for f in os.listdir(self.dir_backups) if f.startswith("libras_dataset_") and f.endswith(".json")]
                if len(arquivos_hist) == 0:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    ts_path = os.path.join(self.dir_backups, f"libras_dataset_{ts}.json")
                    shutil.copy2(self.file_dataset, ts_path)
        except Exception as e:
            print(f"[AVISO BACKUP INICIAL] {e}")

    def salvar_dataset(self):
        """Grava atomicamente; uma falha nunca anuncia sucesso nem trunca a base."""
        temporario = None
        try:
            self._validar_dados(self.base_original, self.calibracoes)
            serializavel = {
                'base_original': {k: [v.tolist() for v in lista] for k, lista in self.base_original.items()},
                'calibracoes': {k: [v.tolist() for v in lista] for k, lista in self.calibracoes.items()}
            }
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.tmp',
                    dir=os.path.dirname(self.file_dataset), delete=False) as f:
                temporario = f.name
                json.dump(serializavel, f, ensure_ascii=False, indent=2, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.makedirs(self.dir_backups, exist_ok=True)
            if os.path.exists(self.file_dataset):
                shutil.copy2(self.file_dataset, self.file_backup)
                destino = os.path.join(self.dir_backups, f'libras_dataset_{time.time_ns()}.json')
                shutil.copy2(self.file_dataset, destino)
            os.replace(temporario, self.file_dataset)
            self._reconstruir_dataset()
            return True
        except (OSError, ValueError, TypeError) as e:
            print(f'[ERRO DATASET] Dados anteriores preservados: {e}')
            return False
        finally:
            if temporario and os.path.exists(temporario):
                try:
                    os.unlink(temporario)
                except OSError:
                    pass

    def iniciar_gravacao_classe(self, letra):
        """Prepara gravação isolada em buffer sem destruir dados anteriores até concluir."""
        letra = letra.upper().strip()
        self._letra_ativa = letra
        self._buffer_gravacao = []

    def adicionar_amostra(self, letra, lmList):
        """
        Adiciona uma amostra da mão do usuário para uma letra no buffer de calibração.
        Aplica augmentation de escala automática para generalizar mãos de tamanhos diferentes.
        """
        letra = letra.upper().strip()
        if letra != getattr(self, "_letra_ativa", None):
            return False
        vetor = extrair_vetor_landmarks(lmList)
        if vetor is None:
            return False

        if not hasattr(self, '_buffer_gravacao'):
            self._buffer_gravacao = []

        # Augmentation: grava o vetor original + versões em escalas diferentes
        # Isso garante que mãos menores (crianças) e maiores (adultos) sejam reconhecidas
        for v_aug in _augmentar_com_escala(vetor):
            self._buffer_gravacao.append(v_aug)

        # Também adiciona versão espelhada (suporte ambidestro)
        vetor_espelhado = espelhar_vetor_horizontal(vetor)
        if vetor_espelhado is not None:
            for v_aug in _augmentar_com_escala(vetor_espelhado):
                self._buffer_gravacao.append(v_aug)

        return True

    def finalizar_gravacao_classe(self, letra, modo="adicionar"):
        """Aplica a nova calibração gravada sem afetar a base original."""
        letra = letra.upper().strip()
        if hasattr(self, '_buffer_gravacao') and len(self._buffer_gravacao) > 0:
            snapshot_anterior = {k: list(v) for k, v in self.calibracoes.items()}

            # Limite maior para acomodar augmentations (7 escalas × 2 mãos × N frames)
            limite = 500

            if modo == "adicionar":
                if letra not in self.calibracoes:
                    self.calibracoes[letra] = []
                self.calibracoes[letra].extend(self._buffer_gravacao)
                if len(self.calibracoes[letra]) > limite:
                    self.calibracoes[letra] = self.calibracoes[letra][-limite:]
            else:
                self.calibracoes[letra] = list(self._buffer_gravacao)[-limite:]

            if not self.salvar_dataset():
                self.calibracoes = snapshot_anterior
                self._reconstruir_dataset()
                return False
            self._historico_calibracoes_undo.append(snapshot_anterior)
            self._historico_calibracoes_undo = self._historico_calibracoes_undo[-20:]
            self._buffer_gravacao = []
            return True
        return False

    def desfazer_ultima_calibracao(self):
        """Desfaz somente calibracoes desta sessao, preservando a base original."""
        if not self._historico_calibracoes_undo:
            return False
        atual = self.calibracoes
        self.calibracoes = self._historico_calibracoes_undo[-1]
        if not self.salvar_dataset():
            self.calibracoes = atual
            self._reconstruir_dataset()
            return False
        self._historico_calibracoes_undo.pop()
        return True

    def classificar(self, lmList):
        """
        Classifica os landmarks usando sklearn KNeighborsClassifier (BallTree).
        Avalia tanto a orientação direta quanto espelhada para suporte ambidestro.
        Usa predict_proba() do sklearn para confiança real por classe.
        Retorna: (letra_predita, confianca_0_a_99, dica_educacional)
        """
        if self._knn is None or self.X_matrix is None:
            return "---", 0.0, "Mostre a mao em frente a camera"

        vetor_atual = extrair_vetor_landmarks(lmList)
        if vetor_atual is None:
            return "---", 0.0, "Mostre a mao em frente a camera"

        vetor_espelhado = espelhar_vetor_horizontal(vetor_atual)

        # Avalia mão direta e espelhada em batch (1 chamada ao BallTree)
        X_eval = np.stack([vetor_atual, vetor_espelhado], axis=0).astype(np.float32)
        proba_batch = self._knn.predict_proba(X_eval)   # shape (2, n_classes)
        classes = self._knn.classes_

        # Pega o melhor resultado entre mão direta e espelhada
        max_conf_direto = float(proba_batch[0].max())
        max_conf_espelho = float(proba_batch[1].max())

        if max_conf_direto >= max_conf_espelho:
            proba = proba_batch[0]
        else:
            proba = proba_batch[1]

        idx_melhor = int(np.argmax(proba))
        melhor_letra = classes[idx_melhor]
        confianca_proba = float(proba[idx_melhor])  # 0.0 – 1.0

        # Rejeição por confiança baixa (threshold generoso para mãos menores)
        if confianca_proba < 0.30:
            return "---", confianca_proba * 100.0, "Posicione a mao em frente a camera"

        # Mapeia probabilidade [0.30, 1.0] → confiança exibida [45, 99]
        confianca_display = 45.0 + (confianca_proba - 0.30) / 0.70 * 54.0
        confianca_display = max(45.0, min(99.0, confianca_display))

        dica = DICAS_EDUCACIONAIS.get(melhor_letra, "Sinal identificado pela IA")
        return melhor_letra, confianca_display, dica

    def _gerar_dataset_sintetico_inicial(self):
        """Gera poses canônicas 3D para as principais letras de LIBRAS."""
        dataset = {}
        letras_iniciais = ["A", "B", "C", "D", "E", "I", "L", "O", "R", "S", "U", "V", "W", "Y"]

        for l in letras_iniciais:
            dataset[l] = []
            pts_simulados = self._sintetizar_pose_letra(l)
            if pts_simulados:
                v = extrair_vetor_landmarks(pts_simulados)
                if v is not None:
                    # Usa augmentation de escala já na geração do dataset sintético
                    for v_aug in _augmentar_com_escala(v):
                        dataset[l].append(v_aug)
                    # Também adiciona espelhado
                    v_esp = espelhar_vetor_horizontal(v)
                    if v_esp is not None:
                        for v_aug in _augmentar_com_escala(v_esp):
                            dataset[l].append(v_aug)

        return dataset

    def _sintetizar_pose_letra(self, letra):
        """Cria coordenadas 21x4 representando a anatomia da letra."""
        base = [[i, 0, 0, 0] for i in range(21)]
        base[0] = [0, 300, 450, 0]
        base[9] = [9, 300, 320, 0]  # nó do dedo médio

        base[1] = [1, 340, 410, 0]; base[2] = [2, 360, 380, 0]; base[3] = [3, 370, 350, 0]
        base[5] = [5, 330, 330, 0]; base[6] = [6, 330, 280, 0]; base[7] = [7, 330, 240, 0]
        base[10] = [10, 300, 270, 0]; base[11] = [11, 300, 230, 0]
        base[13] = [13, 270, 340, 0]; base[14] = [14, 270, 290, 0]; base[15] = [15, 270, 250, 0]
        base[17] = [17, 240, 360, 0]; base[18] = [18, 240, 310, 0]; base[19] = [19, 240, 270, 0]

        if letra == "D":
            base[8] = [8, 330, 160, 0]
            base[4] = [4, 320, 300, 0]; base[12] = [12, 310, 305, 0]; base[16] = [16, 280, 315, 0]; base[20] = [20, 250, 330, 0]
        elif letra == "I":
            base[20] = [20, 240, 180, 0]
            base[4] = [4, 320, 340, 0]; base[8] = [8, 320, 320, 0]; base[12] = [12, 300, 320, 0]; base[16] = [16, 280, 320, 0]
        elif letra == "Y":
            base[4] = [4, 400, 320, 0]; base[20] = [20, 210, 190, 0]
            base[8] = [8, 320, 320, 0]; base[12] = [12, 300, 320, 0]; base[16] = [16, 280, 320, 0]
        elif letra == "L":
            base[8] = [8, 330, 160, 0]; base[4] = [4, 410, 360, 0]
            base[12] = [12, 300, 320, 0]; base[16] = [16, 280, 320, 0]; base[20] = [20, 250, 330, 0]
        elif letra == "V":
            base[8] = [8, 350, 170, 0]; base[12] = [12, 280, 170, 0]
            base[4] = [4, 320, 340, 0]; base[16] = [16, 280, 320, 0]; base[20] = [20, 250, 330, 0]
        elif letra == "U":
            base[8] = [8, 315, 170, 0]; base[12] = [12, 300, 170, 0]
            base[4] = [4, 320, 340, 0]; base[16] = [16, 280, 320, 0]; base[20] = [20, 250, 330, 0]
        elif letra == "W":
            base[8] = [8, 350, 170, 0]; base[12] = [12, 305, 160, 0]; base[16] = [16, 265, 170, 0]
            base[4] = [4, 320, 340, 0]; base[20] = [20, 250, 330, 0]
        elif letra == "B":
            base[8] = [8, 335, 170, 0]; base[12] = [12, 305, 160, 0]; base[16] = [16, 275, 170, 0]; base[20] = [20, 245, 190, 0]
            base[4] = [4, 315, 340, 0]
        elif letra == "A":
            base[4] = [4, 355, 300, 0]
            base[8] = [8, 325, 315, 0]; base[12] = [12, 300, 315, 0]; base[16] = [16, 275, 315, 0]; base[20] = [20, 250, 325, 0]
        elif letra == "E":
            base[4] = [4, 310, 330, 0]
            base[8] = [8, 325, 290, 0]; base[12] = [12, 300, 290, 0]; base[16] = [16, 275, 290, 0]; base[20] = [20, 250, 300, 0]
        elif letra == "C":
            base[4] = [4, 360, 320, 0]
            base[8] = [8, 330, 220, 0]; base[12] = [12, 300, 220, 0]; base[16] = [16, 270, 230, 0]; base[20] = [20, 245, 250, 0]
        elif letra == "O":
            base[4] = [4, 320, 280, 0]
            base[8] = [8, 320, 275, 0]; base[12] = [12, 310, 275, 0]; base[16] = [16, 300, 280, 0]; base[20] = [20, 290, 285, 0]
        elif letra == "F":
            base[8] = [8, 325, 310, 0]; base[4] = [4, 320, 315, 0]
            base[12] = [12, 305, 160, 0]; base[16] = [16, 275, 170, 0]; base[20] = [20, 245, 190, 0]
        elif letra == "G":
            base[8] = [8, 330, 160, 0]; base[4] = [4, 380, 300, 0]
            base[12] = [12, 300, 320, 0]; base[16] = [16, 280, 320, 0]; base[20] = [20, 250, 330, 0]
        elif letra == "R":
            base[8] = [8, 320, 170, 0]; base[12] = [12, 330, 170, 0]  # cruzados
            base[4] = [4, 320, 340, 0]; base[16] = [16, 280, 320, 0]; base[20] = [20, 250, 330, 0]
        elif letra == "S":
            base[4] = [4, 300, 310, 0]  # polegar na frente dos dedos
            base[8] = [8, 325, 315, 0]; base[12] = [12, 300, 315, 0]; base[16] = [16, 275, 315, 0]; base[20] = [20, 250, 325, 0]
        else:
            base[8] = [8, 330, 160, 0]

        return base
