"""
=============================================================================
           IA EDUCACIONAL LIBRAS — STAND ADS UNIMAR ABERTA
=============================================================================
Reconhecimento ultra-rápido de LIBRAS em tempo real via MediaPipe + KNN 73D.
- Suporte ambidestro automático (funciona para mão esquerda ou direita).
- Invariante a escala, posição e pequenas variações de pose.
- Modos interativos: Desafio Educativo, Modo Livre e Soletrador.
Atalhos:
- 7: Alternar modo (0: Livre / 1: Desafio / 2: Soletrador)
- 9: Habilitar Calibração (aperte uma letra A-Z para gravar nova pose)
- 8: Desfazer última calibração desta sessão
- BACKSPACE: Apagar letra   |   DELETE: Limpar palavra
- ESC: Voltar ao menu principal do Stand
=============================================================================
"""

import cv2
import numpy as np
import os
import sys
import time
import random
from collections import deque
import mediapipe as mp

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
import stand_utils

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from libras_ml_engine import LibrasMLEngine, DICAS_EDUCACIONAIS

# Sons em background
tocar_som_acerto = stand_utils.som_acerto
tocar_som_gravar = stand_utils.som_vitoria
tocar_som_letra_adicionada = stand_utils.som_acerto
tocar_som_piii = stand_utils.som_erro


class Soletrador:
    """
    Registra letras soletradas no ar.

    Lógica corrigida:
    - A letra só é registrada quando MESMA LETRA aparece por >= HOLD_FRAMES
      frames consecutivos com confiança >= mínima, seguidos de pausa (mão some ou
      muda de letra). Isso elimina o bug onde qualquer frame "---" resetava o timer.
    - A letra fica bloqueada até a mão sair da frente ou mudar de sinal.
    """
    HOLD_FRAMES = 12       # ~0.4s a 30fps — tempo de estabilidade exigido
    PAUSA_FRAMES = 4       # frames sem mão para desbloquear a letra

    def __init__(self):
        self._letra_atual = ''
        self._frames_estavel = 0
        self._letra_bloqueada = ''
        self._frames_sem_mao = 0

    def atualizar(self, letra, valida=True):
        """
        Atualiza o estado do soletrador a cada frame.
        valida: True se há mão detectada com confiança suficiente.
        Retorna (letra_para_adicionar_ou_None, progresso_0_a_1)
        """
        if not valida:
            self._frames_sem_mao += 1
            self._frames_estavel = 0
            self._letra_atual = ''
            # Desbloqueia a letra após pausa suficiente
            if self._frames_sem_mao >= self.PAUSA_FRAMES:
                self._letra_bloqueada = ''
            return None, 0.0

        self._frames_sem_mao = 0

        # Ignora se a letra ainda está bloqueada (acabou de ser registrada)
        if letra == self._letra_bloqueada:
            return None, 1.0

        # Mudou de letra: reseta contador
        if letra != self._letra_atual:
            self._letra_atual = letra
            self._frames_estavel = 0

        self._frames_estavel += 1
        progresso = min(1.0, self._frames_estavel / self.HOLD_FRAMES)

        if self._frames_estavel >= self.HOLD_FRAMES:
            self._letra_bloqueada = letra
            self._letra_atual = ''
            self._frames_estavel = 0
            return letra, 1.0

        return None, progresso


class SmootherKNN:
    """
    Buffer de suavização temporal para o KNN.
    Mantém os últimos N frames de predição e retorna a letra majoritária.
    NÃO limpa o histórico quando o frame atual é '---' — apenas ignora o frame.
    Isso garante estabilidade por mais de 1 segundo sem interrupções.
    """
    def __init__(self, janela=8):
        self._hist = deque(maxlen=janela)
        self._sem_mao_count = 0
        self._LIMPAR_APOS = 6  # frames consecutivos sem mão para limpar

    def atualizar(self, letra, confianca):
        """
        Recebe a predição bruta do KNN e retorna a letra suavizada.
        Retorna (letra_estavel, confianca_media)
        """
        if letra == "---" or confianca < 45.0:
            self._sem_mao_count += 1
            if self._sem_mao_count >= self._LIMPAR_APOS:
                self._hist.clear()
            return "---", 0.0

        self._sem_mao_count = 0
        self._hist.append((letra, confianca))

        if not self._hist:
            return "---", 0.0

        # Votação ponderada por confiança nos últimos N frames
        votos = {}
        for l, c in self._hist:
            votos[l] = votos.get(l, 0.0) + c

        melhor = max(votos, key=votos.get)
        # Confiança média somente dos frames que votaram na letra majoritária
        conf_media = np.mean([c for l, c in self._hist if l == melhor])
        return melhor, float(conf_media)

    def limpar(self):
        self._hist.clear()
        self._sem_mao_count = 0


def desenhar_retangulo_arredondado(*args, **kwargs):
    return stand_utils.desenhar_retangulo_arredondado(*args, **kwargs)


def aplicar_censura_pixelate(img, bbox, tamanho_bloco=14):
    x1, y1, x2, y2 = bbox
    pad = 25
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(img.shape[1], x2 + pad)
    y2 = min(img.shape[0], y2 + pad)

    if x2 <= x1 or y2 <= y1:
        return

    sub = img[y1:y2, x1:x2]
    h_sub, w_sub = sub.shape[:2]
    small = cv2.resize(sub, (max(1, w_sub // tamanho_bloco), max(1, h_sub // tamanho_bloco)), interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(small, (w_sub, h_sub), interpolation=cv2.INTER_NEAREST)
    img[y1:y2, x1:x2] = pixelated

    tarja_h = 42
    my = (y1 + y2) // 2
    cv2.rectangle(img, (x1 - 10, my - tarja_h // 2), (x2 + 10, my + tarja_h // 2), (10, 10, 15), -1)
    cv2.rectangle(img, (x1 - 10, my - tarja_h // 2), (x2 + 10, my + tarja_h // 2), (0, 0, 255), 2)
    cv2.putText(
        img, "[ CENSURADO ]", (x1 + 10, my + 8),
        cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 0, 255), 2, cv2.LINE_AA
    )


def desenhar_landmarks_biometricos(img, hand_landmarks, w, h):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]
    conexoes = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17)
    ]
    for p1_idx, p2_idx in conexoes:
        cv2.line(img, pts[p1_idx], pts[p2_idx], (0, 220, 255), 2, cv2.LINE_AA)

    pontas = [4, 8, 12, 16, 20]
    for i, pt in enumerate(pts):
        if i in pontas:
            cv2.circle(img, pt, 8, (0, 220, 255), 1, cv2.LINE_AA)
            cv2.circle(img, pt, 5, (0, 255, 140), -1, cv2.LINE_AA)
            cv2.circle(img, pt, 2, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(img, pt, 4, (0, 200, 255), -1, cv2.LINE_AA)
            cv2.circle(img, pt, 2, (255, 255, 255), -1, cv2.LINE_AA)


def _desenhar_barra(img, x, y, w, h, valor_0_1, cor_fill, cor_fundo=(25, 28, 38), cor_borda=(60, 65, 85)):
    """Desenha uma barra de progresso horizontal genérica."""
    cv2.rectangle(img, (x, y), (x + w, y + h), cor_fundo, -1)
    fill = int(w * max(0.0, min(1.0, valor_0_1)))
    if fill > 0:
        cv2.rectangle(img, (x, y), (x + fill, y + h), cor_fill, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), cor_borda, 1)


def main():
    cap = None
    hands_detector = None
    try:
        print("Iniciando IA Educacional de LIBRAS (ADS Unimar)...")
        cap, camera_idx = stand_utils.encontrar_camera(retornar_indice=True)
        if cap is None:
            print("[ERRO] Nenhuma webcam encontrada!")
            raise RuntimeError('Nenhuma webcam disponivel. Conecte uma camera e tente novamente.')

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        mp_hands = mp.solutions.hands
        hands_detector = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55
        )

        ml_engine = LibrasMLEngine()

        nome_janela = "IA Educacional LIBRAS | ADS UNIMAR ABERTA"
        ui = stand_utils.InterfaceStand(nome_janela, 'LABORATORIO LIBRAS', camera_idx,
            ('7  Alternar: livre / desafio / soletrador',
             '9  Habilitar calibracao   |   A-Z  Gravar pose',
             '8  Desfazer ultima calibracao desta sessao',
             'BACKSPACE  Apagar letra   |   DELETE  Limpar palavra',
             'Reconhecimento instantaneo de sinais com suporte ambidestro.'))

        # Modos de Exibição:
        # 0 = MODO LIVRE (Minimalista / Prática livre sem metas)
        # 1 = MODO JOGO DESAFIO (Com metas, pontuação e dicas)
        # 2 = MODO SOLETRADOR (Construa palavras letra por letra no ar)
        modo_tela = 1

        # Variáveis do Modo Desafio
        letras_desafio = [l for l in ["A", "B", "C", "D", "E", "I", "L", "O", "R", "S", "U", "V", "W", "Y"]
                          if ml_engine.dataset.get(l)]
        meta_letra = random.choice(letras_desafio) if letras_desafio else "---"
        score_desafio = 0
        frames_acerto = 0
        FRAMES_NECESSARIOS = 18   # ~0.6s a 30fps para confirmar acerto
        anim_acerto_timer = 0.0

        # Variáveis do Modo Soletrador
        palavra_soletrada = ""
        soletrador = Soletrador()

        # Suavizador temporal de predições
        smoother = SmootherKNN(janela=8)

        # Modo de Calibração / Gravação
        calibracao_habilitada = False
        gravacao_inicio = 0.0
        ultima_amostra = 0.0
        modo_gravando = False
        letra_alvo_gravacao = ""
        frames_gravados = 0
        total_frames_gravar = 20
        calibrado_feedback_txt = ""
        calibrado_feedback_timer = 0.0

        # Easter Egg (Censura de TV) — NÃO MEXER
        easter_egg_censura_ativo = False
        ultimo_som_piii = 0.0

        while True:
            img = ui.ler(cap)

            if ui.espelhar:
                img = cv2.flip(img, 1)

            h, w = img.shape[:2]

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands_detector.process(img_rgb)

            letra_raw = "---"
            confianca_raw = 0.0
            dica_letra = "Posicione a mao em frente a camera"
            hand_found = False
            lmList = []
            hand_bbox = None
            easter_egg_censura_ativo = False
            hand_landmarks_escolhida = None

            if results.multi_hand_landmarks:
                # Seleciona a mão principal em cena pelo tamanho (área do bounding box)
                candidatos = []
                for hand_landmarks in results.multi_hand_landmarks:
                    pts_temp = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
                    area_aprox = (max(p[0] for p in pts_temp) - min(p[0] for p in pts_temp)) * \
                                 (max(p[1] for p in pts_temp) - min(p[1] for p in pts_temp))
                    candidatos.append((area_aprox, hand_landmarks))

                if candidatos:
                    candidatos.sort(key=lambda c: c[0], reverse=True)
                    _, hand_landmarks_escolhida = candidatos[0]
                    hand_found = True

                if hand_found and hand_landmarks_escolhida is not None:
                    pts_x = [int(lm.x * w) for lm in hand_landmarks_escolhida.landmark]
                    pts_y = [int(lm.y * h) for lm in hand_landmarks_escolhida.landmark]
                    hand_bbox = (min(pts_x), min(pts_y), max(pts_x), max(pts_y))

                    for id_pt, lm in enumerate(hand_landmarks_escolhida.landmark):
                        px, py, pz = int(lm.x * w), int(lm.y * h), lm.z
                        lmList.append([id_pt, px, py, pz])

                    # Gravação de calibração em tempo real
                    now_tmp = time.time()
                    if modo_gravando and letra_alvo_gravacao and now_tmp >= gravacao_inicio + 1.0:
                        if now_tmp - ultima_amostra >= 0.10:
                            ultima_amostra = now_tmp
                            if ml_engine.adicionar_amostra(letra_alvo_gravacao, lmList):
                                frames_gravados += 1
                        if frames_gravados >= total_frames_gravar:
                            salvo_ok = ml_engine.finalizar_gravacao_classe(letra_alvo_gravacao)
                            if salvo_ok:
                                tocar_som_gravar()
                            calibrado_feedback_txt = (f"POSE {letra_alvo_gravacao} SALVA COM SUCESSO" if salvo_ok
                                                     else 'FALHA AO SALVAR. BASE ANTERIOR PRESERVADA.')
                            calibrado_feedback_timer = time.time() + 3.0
                            modo_gravando = False
                            letra_alvo_gravacao = ''
                            frames_gravados = 0

                    # Classificação bruta do KNN
                    letra_raw, confianca_raw, dica_letra = ml_engine.classificar(lmList)

                    # Detecção Anatômica do Easter Egg de Censura (🖕) — NÃO MEXER
                    pts_arr = [(lm.x * w, lm.y * h) for lm in hand_landmarks_escolhida.landmark]
                    escala_mao = np.hypot(pts_arr[9][0] - pts_arr[0][0], pts_arr[9][1] - pts_arr[0][1])
                    if escala_mao < 10.0:
                        escala_mao = 100.0

                    medio_ereto = (pts_arr[12][1] < pts_arr[10][1]) and (pts_arr[12][1] < pts_arr[9][1] - (escala_mao * 0.40))
                    indicador_fechado = pts_arr[8][1] > pts_arr[6][1]
                    anelar_fechado = pts_arr[16][1] > pts_arr[14][1]
                    mindinho_fechado = pts_arr[20][1] > pts_arr[18][1]

                    if medio_ereto and indicador_fechado and anelar_fechado and mindinho_fechado:
                        easter_egg_censura_ativo = True

                    if not easter_egg_censura_ativo:
                        desenhar_landmarks_biometricos(img, hand_landmarks_escolhida, w, h)

            # Suavização temporal: só limpa após vários frames sem mão
            letra_suavizada, confianca_val = smoother.atualizar(letra_raw, confianca_raw)
            if letra_suavizada != "---":
                dica_letra = DICAS_EDUCACIONAIS.get(letra_suavizada, dica_letra)

            now = time.time()

            # Cancelamento de gravação por timeout
            if modo_gravando and now - gravacao_inicio > 12:
                modo_gravando = False
                ml_engine._buffer_gravacao = []
                calibrado_feedback_txt = 'CALIBRACAO CANCELADA: MAO AUSENTE OU INSTAVEL'
                calibrado_feedback_timer = now + 3

            # Disparo do Easter Egg de Censura — NÃO MEXER
            if easter_egg_censura_ativo and hand_bbox is not None:
                aplicar_censura_pixelate(img, hand_bbox, tamanho_bloco=14)
                if now - ultimo_som_piii > 0.22:
                    tocar_som_piii()
                    ultimo_som_piii = now

            # Rótulo e Cores de exibição
            if easter_egg_censura_ativo:
                lbl_show = "[X]"
                cor_glow = (0, 0, 255)
            else:
                lbl_show = letra_suavizada
                cor_glow = (0, 255, 140) if letra_suavizada != "---" else (90, 95, 110)

            # =================================================================
            # RENDERIZAÇÃO DO HUD — COMPACTO E LIMPO
            # =================================================================

            # -----------------------------------------------------------------
            # MODO 0: MODO LIVRE (MINIMALISTA)
            # -----------------------------------------------------------------
            if modo_tela == 0:
                badge_w = 300
                badge_h = 100
                bx = w - badge_w - 20
                by = 20
                desenhar_retangulo_arredondado(
                    img, (bx, by), (bx + badge_w, by + badge_h),
                    cor_fundo=(12, 14, 22), cor_borda=(0, 220, 255), raio=14, alpha=0.90, espessura_borda=1
                )
                cv2.putText(img, "PRATICA LIVRE", (bx + 18, by + 24),
                            cv2.FONT_HERSHEY_DUPLEX, 0.44, (0, 220, 255), 1, cv2.LINE_AA)

                if lbl_show != "---":
                    cv2.putText(img, lbl_show, (bx + 18, by + 80),
                                cv2.FONT_HERSHEY_DUPLEX, 2.2, cor_glow, 2, cv2.LINE_AA)
                    cv2.putText(img, f"{confianca_val:.0f}%", (bx + 110, by + 56),
                                cv2.FONT_HERSHEY_DUPLEX, 0.52, (200, 205, 215), 1, cv2.LINE_AA)
                    dica_curta = dica_letra[:34]
                    cv2.putText(img, dica_curta, (bx + 110, by + 78),
                                cv2.FONT_HERSHEY_DUPLEX, 0.36, (150, 155, 170), 1, cv2.LINE_AA)
                else:
                    cv2.putText(img, "---", (bx + 18, by + 80),
                                cv2.FONT_HERSHEY_DUPLEX, 2.2, (90, 95, 110), 2, cv2.LINE_AA)
                    cv2.putText(img, "Mostre a mao", (bx + 110, by + 62),
                                cv2.FONT_HERSHEY_DUPLEX, 0.44, (120, 125, 140), 1, cv2.LINE_AA)

            # -----------------------------------------------------------------
            # MODO 1: MODO JOGO DESAFIO EDUCATIVO — HUD COMPACTO
            # -----------------------------------------------------------------
            elif modo_tela == 1:
                # Lógica de acerto baseada em frames (não em tempo) — mais robusta
                letra_acertou = (hand_found and not calibracao_habilitada and not modo_gravando
                                 and not easter_egg_censura_ativo
                                 and letra_suavizada == meta_letra and confianca_val >= 60.0)
                if letra_acertou:
                    frames_acerto += 1
                else:
                    frames_acerto = 0

                progresso_segurar = min(1.0, frames_acerto / FRAMES_NECESSARIOS)

                if frames_acerto >= FRAMES_NECESSARIOS:
                    score_desafio += 1
                    tocar_som_acerto()
                    anim_acerto_timer = now + 1.2
                    outras = [l for l in letras_desafio if l != meta_letra]
                    meta_letra = random.choice(outras) if outras else meta_letra
                    frames_acerto = 0
                    smoother.limpar()

                # HUD compacto: 310×230px (era 420×360px)
                hud_w = 310
                hud_h = 230
                hud_x = w - hud_w - 20
                hud_y = 20

                desenhar_retangulo_arredondado(
                    img, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h),
                    cor_fundo=(12, 14, 22), cor_borda=(0, 220, 255), raio=14, alpha=0.90, espessura_borda=1
                )

                # Linha 1: título
                cv2.putText(img, "DESAFIO IA LIBRAS", (hud_x + 18, hud_y + 30),
                            cv2.FONT_HERSHEY_DUPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.line(img, (hud_x + 14, hud_y + 40), (hud_x + hud_w - 14, hud_y + 40),
                         (40, 45, 62), 1, cv2.LINE_AA)

                # Letra detectada — grande e central
                cv2.putText(img, "DETECTADO:", (hud_x + 18, hud_y + 62),
                            cv2.FONT_HERSHEY_DUPLEX, 0.38, (140, 145, 165), 1, cv2.LINE_AA)
                cv2.putText(img, lbl_show, (hud_x + 18, hud_y + 120),
                            cv2.FONT_HERSHEY_DUPLEX, 2.2, cor_glow, 2, cv2.LINE_AA)

                # Meta
                cv2.line(img, (hud_x + 14, hud_y + 132), (hud_x + hud_w - 14, hud_y + 132),
                         (40, 45, 62), 1, cv2.LINE_AA)
                cv2.putText(img, f"META: LETRA '{meta_letra}'", (hud_x + 18, hud_y + 158),
                            cv2.FONT_HERSHEY_DUPLEX, 0.70, (0, 230, 255), 2, cv2.LINE_AA)

                # Barra de progresso de acerto
                _desenhar_barra(img, hud_x + 18, hud_y + 168,
                                hud_w - 36, 10, progresso_segurar, (0, 255, 180))

                # Score
                cv2.putText(img, f"ACERTOS: {score_desafio}", (hud_x + 18, hud_y + 210),
                            cv2.FONT_HERSHEY_DUPLEX, 0.62, (0, 255, 140), 2, cv2.LINE_AA)

                # Toast de acerto centralizado
                if now < anim_acerto_timer:
                    cx_t = w // 2 - 200
                    cy_t = h // 2 - 34
                    desenhar_retangulo_arredondado(
                        img, (cx_t, cy_t), (cx_t + 400, cy_t + 68),
                        cor_fundo=(8, 20, 15), cor_borda=(0, 255, 140), raio=12, alpha=0.92, espessura_borda=2
                    )
                    cv2.putText(img, "BOA! SINAL CORRETO!", (cx_t + 30, cy_t + 44),
                                cv2.FONT_HERSHEY_DUPLEX, 0.72, (0, 255, 140), 2, cv2.LINE_AA)

            # -----------------------------------------------------------------
            # MODO 2: MODO SOLETRADOR
            # -----------------------------------------------------------------
            elif modo_tela == 2:
                valida = (hand_found and not modo_gravando and not calibracao_habilitada
                          and not easter_egg_censura_ativo
                          and len(letra_suavizada) == 1 and letra_suavizada.isalpha()
                          and confianca_val >= 60.0)

                nova_letra, prog_soletrar = soletrador.atualizar(letra_suavizada, valida)
                if nova_letra and len(palavra_soletrada) < 18:
                    palavra_soletrada += nova_letra
                    tocar_som_letra_adicionada()

                # Card superior central — soletrador
                card_w = 620
                card_h = 88
                cx_s = w // 2 - card_w // 2
                cy_s = 18
                desenhar_retangulo_arredondado(
                    img, (cx_s, cy_s), (cx_s + card_w, cy_s + card_h),
                    cor_fundo=(12, 14, 22), cor_borda=(0, 220, 255), raio=14, alpha=0.90, espessura_borda=2
                )
                cv2.putText(img, "SOLETRADOR DE LIBRAS", (cx_s + 18, cy_s + 24),
                            cv2.FONT_HERSHEY_DUPLEX, 0.44, (0, 220, 255), 1, cv2.LINE_AA)

                palavra_display = palavra_soletrada if palavra_soletrada else "Segure a pose para soletrar..."
                cor_palavra = (0, 255, 140) if palavra_soletrada else (110, 115, 135)
                cv2.putText(img, palavra_display, (cx_s + 18, cy_s + 58),
                            cv2.FONT_HERSHEY_DUPLEX, 0.92, cor_palavra, 2, cv2.LINE_AA)

                cv2.putText(img, "Retire a mao para repetir  |  BACKSPACE: apagar  |  DELETE: limpar",
                            (cx_s + 18, cy_s + 78), cv2.FONT_HERSHEY_DUPLEX, 0.34,
                            (140, 145, 165), 1, cv2.LINE_AA)

                # Pílula no canto: letra atual + barra de progresso
                bx = w - 175
                by = 22
                desenhar_retangulo_arredondado(
                    img, (bx, by), (bx + 155, by + 88),
                    (12, 14, 22), (0, 220, 255), raio=12, alpha=0.88
                )
                cv2.putText(img, lbl_show, (bx + 14, by + 58),
                            cv2.FONT_HERSHEY_DUPLEX, 1.9, cor_glow, 2, cv2.LINE_AA)
                cv2.putText(img, f"{confianca_val:.0f}%", (bx + 82, by + 48),
                            cv2.FONT_HERSHEY_DUPLEX, 0.46, (180, 185, 200), 1, cv2.LINE_AA)

                if prog_soletrar > 0:
                    _desenhar_barra(img, bx + 14, by + 68, 127, 8,
                                    prog_soletrar, (0, 255, 140))

            # Banner de confirmação de calibração
            if time.time() < calibrado_feedback_timer:
                cx_c = w // 2 - 260
                cy_c = 70
                desenhar_retangulo_arredondado(
                    img, (cx_c, cy_c), (cx_c + 520, cy_c + 50),
                    cor_fundo=(10, 35, 20), cor_borda=(0, 255, 140), raio=12, alpha=0.94, espessura_borda=2
                )
                cv2.putText(img, calibrado_feedback_txt, (cx_c + 18, cy_c + 32),
                            cv2.FONT_HERSHEY_DUPLEX, 0.50, (0, 255, 140), 1, cv2.LINE_AA)

            # Modal de calibração
            if modo_gravando:
                cx_m = w // 2 - 240
                cy_m = h // 2 - 65
                desenhar_retangulo_arredondado(
                    img, (cx_m, cy_m), (cx_m + 480, cy_m + 130),
                    cor_fundo=(10, 12, 18), cor_borda=(0, 255, 180), raio=14, alpha=0.92, espessura_borda=2
                )
                cv2.putText(img, f"CALIBRANDO: '{letra_alvo_gravacao}'",
                            (cx_m + 30, cy_m + 40), cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 255, 180), 2, cv2.LINE_AA)
                cv2.putText(img, "Prepare a pose (1s) e mantenha estavel.",
                            (cx_m + 30, cy_m + 68), cv2.FONT_HERSHEY_DUPLEX, 0.46, (200, 210, 220), 1, cv2.LINE_AA)
                _desenhar_barra(img, cx_m + 30, cy_m + 84, 420, 14,
                                frames_gravados / float(total_frames_gravar), (0, 220, 255))

            estado_calib = 'CALIBRACAO ON: A-Z' if calibracao_habilitada else '9: calibracao'
            rotulo_modo = ["LIVRE", "DESAFIO", "SOLETRAR"][modo_tela % 3]
            cmd, char = ui.mostrar(img, f'7: modo {rotulo_modo} | {estado_calib}')
            cap = ui.tratar(cmd, cap)
            if cmd == 'ESC':
                break
            if cmd in ('CAMERA', 'ESPELHO', 'MODO', 'REINICIAR', 'CALIBRACAO'):
                frames_acerto = 0
                soletrador = Soletrador()
                smoother.limpar()
                modo_gravando = False
                ml_engine._buffer_gravacao = []
            if cmd == 'MODO':
                modo_tela = (modo_tela + 1) % 3
            elif cmd == 'CALIBRACAO':
                calibracao_habilitada = not calibracao_habilitada
            elif cmd == 'DESFAZER':
                modo_gravando = False
                ml_engine._buffer_gravacao = []
                ok = ml_engine.desfazer_ultima_calibracao()
                calibrado_feedback_txt = 'CALIBRACAO DESFEITA' if ok else 'NENHUMA CALIBRACAO DESFEITA'
                calibrado_feedback_timer = time.time() + 3
            elif cmd == 'REINICIAR':
                score_desafio = 0
                palavra_soletrada = ''
                calibracao_habilitada = False
                meta_letra = random.choice(letras_desafio) if letras_desafio else '---'
            elif cmd == 'BACKSPACE' and modo_tela == 2:
                palavra_soletrada = palavra_soletrada[:-1]
            elif cmd == 'DELETE' and modo_tela == 2:
                palavra_soletrada = ''
            elif cmd in ('ACAO', 'ENTER') and modo_tela == 2:
                if palavra_soletrada and len(palavra_soletrada) < 18 and not palavra_soletrada.endswith(' '):
                    palavra_soletrada += ' '
            elif char and char.isascii() and char.isalpha() and calibracao_habilitada:
                modo_gravando = True
                letra_alvo_gravacao = char.upper()
                frames_gravados = 0
                gravacao_inicio = time.time()
                ultima_amostra = 0
                ml_engine.iniciar_gravacao_classe(letra_alvo_gravacao)

    finally:
        if cap is not None:
            cap.release()
        if hands_detector is not None:
            hands_detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
