"""Math Blitz: contas de 0 a 10, confirmacao por gesto e recorde local.
Duracao configuravel. 4: reiniciar; 6/ENTER: iniciar; 0: ajuda."""

import cv2
import mediapipe as mp
import numpy as np
import os
import sys
import time
import math
import random
import json
import threading

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
import stand_utils

# Sons procedurais nativos do Windows (TODOS em background thread para não travar o loop)
try:
    import winsound
    def _beep_bg(*beeps):
        if stand_utils.AUDIO_MUTED:
            return
        def _w():
            for freq, dur in beeps:
                winsound.Beep(freq, dur)
        threading.Thread(target=_w, daemon=True).start()
    def tocar_som_acerto():
        _beep_bg((988, 70), (1318, 110))
    def tocar_som_tick():
        _beep_bg((880, 40),)
    def tocar_som_erro():
        _beep_bg((330, 80), (260, 100))
    def tocar_som_vitoria():
        _beep_bg((523, 60), (659, 60), (784, 60), (1046, 60))
    def tocar_som_fim():
        _beep_bg((440, 90), (370, 90), (311, 90))
except Exception:
    def tocar_som_acerto(): pass
    def tocar_som_tick(): pass
    def tocar_som_erro(): pass
    def tocar_som_vitoria(): pass
    def tocar_som_fim(): pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_RECORDE = os.path.join(SCRIPT_DIR, "recorde_math.json")

def carregar_recorde():
    if os.path.exists(FILE_RECORDE):
        try:
            with open(FILE_RECORDE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("recorde", 0)
        except Exception:
            return 0
    return 0

def salvar_recorde(novo_score):
    try:
        with open(FILE_RECORDE, "w", encoding="utf-8") as f:
            json.dump({"recorde": novo_score, "atualizado": time.strftime("%d/%m/%Y %H:%M")}, f, indent=2)
    except Exception as e:
        print(f"[ERRO RECORDE] {e}")

# =============================================================================
# SISTEMA DE PARTÍCULAS / EXPLOSÃO DE ACERTO
# =============================================================================
class Particula:
    def __init__(self, x, y, cor=None):
        self.x = float(x)
        self.y = float(y)
        ang = random.uniform(0, 2 * math.pi)
        vel = random.uniform(4.0, 13.0)
        self.vx = math.cos(ang) * vel
        self.vy = math.sin(ang) * vel - random.uniform(2.0, 5.0)
        self.cor = cor or random.choice([(0, 255, 140), (0, 220, 255), (255, 200, 0), (255, 255, 255)])
        self.raio = random.randint(3, 6)
        self.vida = 1.0

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += 0.38
        self.vida -= 0.04
        return self.vida > 0

    def draw(self, img):
        if self.vida <= 0:
            return
        pt = (int(self.x), int(self.y))
        cv2.circle(img, pt, max(1, int(self.raio * self.vida)), self.cor, -1, cv2.LINE_AA)

# =============================================================================
# UTILITÁRIOS VISUAIS (GLASSMORPHISM CYBER-CLEAN)
# =============================================================================
def desenhar_retangulo_arredondado(*args, **kwargs):
    return stand_utils.desenhar_retangulo_arredondado(*args, **kwargs)



def analisar_dedos_mao(hand_landmarks, is_right_hand, w, h):
    """Retorna lista de 5 booleanos para cada dedo e coordenadas das pontas erguidas."""
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]
    escala = max(10.0, math.hypot(pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]))

    dedos_up = [False, False, False, False, False]
    tip_ids = [8, 12, 16, 20]
    pip_ids = [6, 10, 14, 18]

    # Indicador, Médio, Anelar, Mindinho
    for i, (tip, pip) in enumerate(zip(tip_ids, pip_ids)):
        if pts[tip][1] < pts[pip][1] - (escala * 0.10):
            dedos_up[i + 1] = True

    # Polegar
    dist_p4_p17 = math.hypot(pts[4][0] - pts[17][0], pts[4][1] - pts[17][1]) / escala
    dist_p4_p2 = math.hypot(pts[4][0] - pts[2][0], pts[4][1] - pts[2][1]) / escala
    if dist_p4_p17 > 0.65 and dist_p4_p2 > 0.35:
        dedos_up[0] = True

    pontas = []
    ids_pontas = [4, 8, 12, 16, 20]
    for i, erguido in enumerate(dedos_up):
        if erguido:
            pontas.append(pts[ids_pontas[i]])

    return dedos_up, pontas, pts

# =============================================================================
# FLUXO PRINCIPAL DO MATH BLITZ
# =============================================================================
def main():
    cap = None
    detector = None
    hands_detector = None
    try:
        print("Iniciando Math Blitz: Desafio dos Dedos (ADS Unimar Aberta)...")
        cap, camera_idx = stand_utils.encontrar_camera(retornar_indice=True)
        if cap is None:
            print("[ERRO] Nenhuma webcam compatível encontrada!")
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

        nome_janela = "Math Blitz: Desafio dos Dedos | ADS UNIMAR ABERTA"
        ui = stand_utils.InterfaceStand(nome_janela, 'MATH BLITZ', camera_idx,
            ('4 / 6 / ENTER  Iniciar uma nova partida', 'Zero: mostre um punho fechado; ausencia de mao nao vale zero.',
             'Mantenha as palmas voltadas para a camera e os dedos para cima.'))

        # Estados do Jogo:
        # 0 = Tela Inicial (Pronto para começar)
        # 1 = Partida Ativa (45 segundos de jogo)
        # 2 = Game Over (Placar e Recorde)
        estado = 0

        duracao_jogo = float(ui.config['duracao_math_s'])
        tempo_inicio = 0.0
        score = 0
        combo = 1
        recorde = carregar_recorde()
        novo_recorde_batido = False

        pergunta_txt = ""
        resposta_alvo = 0
        tempo_resposta_sustentada = 0.0
        anim_acerto_timer = 0.0

        aguardando_liberacao = False
        resposta_anterior_confirmada = None
        transicao_bloqueio_ate = 0.0

        particulas = []
        fps_tempo = time.time()
        fps_cont = 0
        fps_display = 0

        ultimo_tick_seg = -1  # controla disparo do tick 1x por segundo

        def sortear_desafio():
            nonlocal pergunta_txt, resposta_alvo
            resp_antiga = resposta_alvo
            nova_resp = resp_antiga
            nova_pergunta = ""
            for _ in range(100):
                tipo = random.choice(["soma", "soma", "sub", "mult", "direto"])
                if tipo == "soma":
                    a = random.randint(1, 5)
                    b = random.randint(1, 5)
                    nova_resp = a + b
                    nova_pergunta = f"QUANTO E: {a} + {b} = ?"
                elif tipo == "sub":
                    a = random.randint(4, 10)
                    b = random.randint(0, a)
                    nova_resp = a - b
                    nova_pergunta = f"QUANTO E: {a} - {b} = ?"
                elif tipo == "mult":
                    a = random.randint(1, 5)
                    b = random.randint(1, 2)
                    nova_resp = a * b
                    nova_pergunta = f"QUANTO E: {a} x {b} = ?"
                else:
                    nova_resp = random.randint(0, 10)
                    nova_pergunta = f"MOSTRE EXATAMENTE: {nova_resp} DEDOS!"
                if nova_resp != resp_antiga:
                    break
            if nova_resp == resp_antiga:
                nova_resp = (resp_antiga + 1) % 11
                nova_pergunta = f"MOSTRE EXATAMENTE: {nova_resp} DEDOS!"
            resposta_alvo = nova_resp
            pergunta_txt = nova_pergunta

        while True:
            img = ui.ler(cap)

            if ui.espelhar:
                img = cv2.flip(img, 1)

            h, w = img.shape[:2]
            now = time.time()

            # OTIMIZAÇÃO CRÍTICA DE FPS: Inferência MediaPipe em 640x360
            img_small = cv2.resize(img, (640, 360), interpolation=cv2.INTER_LINEAR)
            img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
            results = hands_detector.process(img_rgb)

            total_dedos = 0
            pontas_dedos = []
            maos_detectadas = len(results.multi_hand_landmarks) if (results.multi_hand_landmarks and results.multi_handedness) else 0

            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness_info in zip(results.multi_hand_landmarks, results.multi_handedness):
                    label_raw = handedness_info.classification[0].label
                    is_right_hand = (label_raw == "Right") if ui.espelhar else (label_raw == "Left")

                    dedos_up, pontas, pts_raw = analisar_dedos_mao(hand_landmarks, is_right_hand, w, h)
                    total_dedos += sum(dedos_up)
                    pontas_dedos.extend(pontas)

                    # Esqueleto Biométrico Cyber
                    conexoes = [
                        (0, 1), (1, 2), (2, 3), (3, 4),
                        (0, 5), (5, 6), (6, 7), (7, 8),
                        (5, 9), (9, 10), (10, 11), (11, 12),
                        (9, 13), (13, 14), (14, 15), (15, 16),
                        (13, 17), (17, 18), (18, 19), (19, 20),
                        (0, 17)
                    ]
                    cor_linha = (0, 220, 255) if is_right_hand else (255, 180, 0)
                    for p1, p2 in conexoes:
                        cv2.line(img, pts_raw[p1], pts_raw[p2], cor_linha, 1, cv2.LINE_AA)
                    for pt in pts_raw:
                        cv2.circle(img, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)

            # Atualiza partículas
            particulas = [p for p in particulas if p.update()]
            for p in particulas:
                p.draw(img)

            # ---------------------------------------------------------------------
            # ESTADO 0: TELA INICIAL (BOAS-VINDAS)
            # ---------------------------------------------------------------------
            if estado == 0:
                scrim = np.full(img.shape, (10, 12, 20), dtype=np.uint8)
                cv2.addWeighted(scrim, 0.75, img, 0.25, 0, img)

                cx = w // 2 - 340
                cy = h // 2 - 170
                desenhar_retangulo_arredondado(
                    img, (cx, cy), (cx + 680, cy + 340),
                    cor_fundo=(12, 14, 24), cor_borda=(0, 255, 140), raio=16, alpha=0.92, espessura_borda=2
                )

                cv2.putText(img, "ADS * UNIMAR ABERTA", (cx + 40, cy + 45),
                            cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)
                cv2.putText(img, "MATH BLITZ: DESAFIO DOS DEDOS", (cx + 40, cy + 85),
                            cv2.FONT_HERSHEY_DUPLEX, 0.88, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.line(img, (cx + 40, cy + 105), (cx + 640, cy + 105), (45, 55, 75), 1)

                cv2.putText(img, "Resolva continhas no ar mostrando a quantidade de dedos!", (cx + 40, cy + 150),
                            cv2.FONT_HERSHEY_DUPLEX, 0.50, (210, 215, 225), 1, cv2.LINE_AA)
                cv2.putText(img, "Use as duas maos simultaneamente (de 0 a 10 dedos)!", (cx + 40, cy + 185),
                            cv2.FONT_HERSHEY_DUPLEX, 0.50, (0, 220, 255), 1, cv2.LINE_AA)
                cv2.putText(img, f"Maior Recorde de Todo o Evento: {recorde} PONTOS", (cx + 40, cy + 230),
                            cv2.FONT_HERSHEY_DUPLEX, 0.58, (255, 200, 0), 1, cv2.LINE_AA)

                cv2.line(img, (cx + 40, cy + 258), (cx + 640, cy + 258), (45, 55, 75), 1)
                cv2.putText(img, "Pressione [6] ou [ENTER] para Iniciar a Partida!", (cx + 40, cy + 298),
                            cv2.FONT_HERSHEY_DUPLEX, 0.62, (0, 255, 140), 2, cv2.LINE_AA)

            # ---------------------------------------------------------------------
            # ESTADO 1: PARTIDA ATIVA (45 SEGUNDOS)
            # ---------------------------------------------------------------------
            elif estado == 1:
                tempo_decorrido = now - tempo_inicio
                tempo_restante = max(0.0, duracao_jogo - tempo_decorrido)

                # Efeito sonoro do timer nos últimos 5 segundos (1 beep por segundo)
                seg_atual = int(tempo_restante)
                if tempo_restante <= 5.0 and seg_atual != ultimo_tick_seg and seg_atual >= 0:
                    ultimo_tick_seg = seg_atual
                    tocar_som_tick()

                # Fim do Tempo -> Game Over
                if tempo_restante <= 0:
                    estado = 2
                    if score > recorde:
                        recorde = score
                        salvar_recorde(recorde)
                        novo_recorde_batido = True
                        tocar_som_vitoria()
                    else:
                        novo_recorde_batido = False
                        tocar_som_fim()

                # Card Superior com Pergunta
                card_w = 640
                card_h = 145
                cx = w // 2 - card_w // 2
                cy = 20

                cor_borda = (0, 255, 140) if (now < anim_acerto_timer) else (0, 220, 255)
                desenhar_retangulo_arredondado(
                    img, (cx, cy), (cx + card_w, cy + card_h),
                    cor_fundo=(12, 14, 24), cor_borda=cor_borda, raio=14, alpha=0.92, espessura_borda=2
                )

                # Barra de Informações do Jogo
                cv2.putText(
                    img, f"SCORE: {score}   |   COMBO: x{combo}   |   TEMPO: {int(tempo_restante)}s",
                    (cx + 35, cy + 34), cv2.FONT_HERSHEY_DUPLEX, 0.48, (255, 200, 0), 1, cv2.LINE_AA
                )

                # Pergunta Central
                cv2.putText(
                    img, pergunta_txt, (cx + 35, cy + 88),
                    cv2.FONT_HERSHEY_DUPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA
                )

                # Feedback dos Dedos do Jogador
                cor_feedback = (0, 255, 140) if total_dedos == resposta_alvo else (0, 220, 255)
                cv2.putText(
                    img, f"Voce esta mostrando: {total_dedos} dedos", (cx + 35, cy + 124),
                    cv2.FONT_HERSHEY_DUPLEX, 0.48, cor_feedback, 1, cv2.LINE_AA
                )

                # Barra de Progresso do Tempo Restante
                prog_t = tempo_restante / duracao_jogo
                w_prog = card_w - 70
                cv2.rectangle(img, (cx + 35, cy + card_h - 10), (cx + 35 + w_prog, cy + card_h - 5), (30, 35, 50), -1)
                cv2.rectangle(img, (cx + 35, cy + card_h - 10), (cx + 35 + int(w_prog * prog_t), cy + card_h - 5), (0, 255, 140), -1)

                # Validação da Resposta com proteção Anti-Auto-Scoring
                if estado != 1:
                    tempo_resposta_sustentada = 0.0
                elif aguardando_liberacao:
                    if maos_detectadas == 0 or (resposta_anterior_confirmada is not None and total_dedos != resposta_anterior_confirmada):
                        aguardando_liberacao = False
                    tempo_resposta_sustentada = 0.0
                else:
                    if total_dedos == resposta_alvo and now > transicao_bloqueio_ate and maos_detectadas > 0:
                        if tempo_resposta_sustentada == 0.0:
                            tempo_resposta_sustentada = now
                        elif now - tempo_resposta_sustentada >= 0.32:
                            # Acertou!
                            pontos = 100 * combo
                            score += pontos
                            combo = min(5, combo + 1)
                            anim_acerto_timer = now + 0.55
                            tocar_som_acerto()

                            resposta_anterior_confirmada = resposta_alvo
                            aguardando_liberacao = True
                            transicao_bloqueio_ate = now + 0.25

                            # Partículas nas pontas dos dedos
                            for pt in pontas_dedos:
                                for _ in range(6):
                                    particulas.append(Particula(pt[0], pt[1]))

                            sortear_desafio()
                            tempo_resposta_sustentada = 0.0
                    else:
                        # Quebra de combo: o jogador mostrou os dedos errados
                        if tempo_resposta_sustentada > 0 and combo > 1:
                            combo = 1  # perde o combo
                            tocar_som_erro()
                        tempo_resposta_sustentada = 0.0

            # ---------------------------------------------------------------------
            # ESTADO 2: GAME OVER (PLACAR E RECORDE DO EVENTO)
            # ---------------------------------------------------------------------
            elif estado == 2:
                scrim = np.full(img.shape, (10, 12, 20), dtype=np.uint8)
                cv2.addWeighted(scrim, 0.82, img, 0.18, 0, img)

                cx = w // 2 - 320
                cy = h // 2 - 150
                desenhar_retangulo_arredondado(
                    img, (cx, cy), (cx + 640, cy + 300),
                    cor_fundo=(12, 14, 24), cor_borda=(0, 255, 140), raio=16, alpha=0.94, espessura_borda=2
                )

                cv2.putText(img, "FIM DE JOGO!", (cx + 205, cy + 50),
                            cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 255, 140), 2, cv2.LINE_AA)
                cv2.line(img, (cx + 40, cy + 70), (cx + 600, cy + 70), (45, 55, 75), 1)

                cv2.putText(img, f"SUA PONTUACAO FINAL: {score} PONTOS", (cx + 45, cy + 125),
                            cv2.FONT_HERSHEY_DUPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

                if novo_recorde_batido:
                    cv2.putText(img, "NOVO RECORDE DO STAND BATIDO! PARABENS!", (cx + 45, cy + 175),
                                cv2.FONT_HERSHEY_DUPLEX, 0.58, (0, 255, 140), 2, cv2.LINE_AA)
                else:
                    cv2.putText(img, f"MAIOR RECORDE DO EVENTO: {recorde} PONTOS", (cx + 45, cy + 175),
                                cv2.FONT_HERSHEY_DUPLEX, 0.62, (255, 200, 0), 1, cv2.LINE_AA)

                cv2.line(img, (cx + 40, cy + 215), (cx + 600, cy + 215), (45, 55, 75), 1)
                cv2.putText(img, "Pressione [6] ou [ENTER] para Jogar Novamente!", (cx + 45, cy + 260),
                            cv2.FONT_HERSHEY_DUPLEX, 0.58, (0, 220, 255), 1, cv2.LINE_AA)

            cmd, char = ui.mostrar(img, '0-10 dedos | Segure a resposta por 0.32s')
            cap = ui.tratar(cmd, cap)
            if cmd == 'ESC':
                break
            if cmd in ('CAMERA', 'ESPELHO'):
                tempo_resposta_sustentada = 0.0
                aguardando_liberacao = True
                resposta_anterior_confirmada = total_dedos
            if cmd == 'REINICIAR' or (cmd in ('ACAO', 'ENTER') and estado != 1):
                estado = 1
                score, combo = 0, 1
                tempo_inicio = time.time()
                aguardando_liberacao = True
                resposta_anterior_confirmada = total_dedos
                tempo_resposta_sustentada = 0.0
                transicao_bloqueio_ate = 0.0
                ultimo_tick_seg = -1
                novo_recorde_batido = False
                particulas.clear()
                sortear_desafio()

    finally:
        if cap is not None:
            cap.release()
        if hands_detector is not None:
            hands_detector.close()
        if detector is not None:
            detector.hands.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
