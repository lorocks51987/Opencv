"""
=============================================================================
     STAND UTILS - MÓDULO COMPARTILHADO (ADS UNIMAR ABERTA)
=============================================================================
Utilitários visuais e de infraestrutura compartilhados entre todos os projetos
do stand para eliminar duplicação de código e garantir consistência visual.
=============================================================================
"""

import cv2
import numpy as np
import os
import threading

# =============================================================================
# GLASSMORPHISM CARD (VERSÃO ÚNICA, OTIMIZADA)
# =============================================================================
def desenhar_retangulo_arredondado(img, pt1, pt2, cor_fundo, cor_borda, raio=14, alpha=0.85, espessura_borda=1):
    """Desenha card translúcido de alta performance operando direto na ROI."""
    x1, y1 = pt1
    x2, y2 = pt2
    ih, iw = img.shape[:2]
    x1 = max(0, min(iw - 1, x1))
    y1 = max(0, min(ih - 1, y1))
    x2 = max(0, min(iw, x2))
    y2 = max(0, min(ih, y2))
    w = x2 - x1
    h = y2 - y1

    if w <= 0 or h <= 0:
        return img

    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, cor_fundo)
    r = max(0, min(int(raio), (w-1)//2, (h-1)//2))
    mask = np.zeros((h,w), np.uint8)
    cv2.rectangle(mask, (r,0), (w-r-1,h-1),255,-1)
    cv2.rectangle(mask, (0,r), (w-1,h-r-1),255,-1)
    for cx, cy in ((r,r),(w-r-1,r),(r,h-r-1),(w-r-1,h-r-1)):
        cv2.circle(mask,(cx,cy),r,255,-1)
    blended = cv2.addWeighted(overlay,alpha,roi,1-alpha,0)
    roi[mask>0] = blended[mask>0]
    if espessura_borda > 0:
        contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(roi,contours,-1,cor_borda,espessura_borda,cv2.LINE_AA)

    return img


# =============================================================================
# BUSCA INTELIGENTE DE CÂMERA (UNIFICADA)
# =============================================================================
def _abrir_camera(idx, largura, altura, permitir_preta=False):
    backend = cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY
    cap = cv2.VideoCapture(idx, backend)
    try:
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, largura)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, altura)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    # Rejeita câmera virtual ou inativa que gera apenas tela preta (brilho ~0)
                    if permitir_preta or np.mean(frame) > 1.0:
                        return cap
    except cv2.error:
        pass
    cap.release()
    return None


def encontrar_camera(indices=None, retornar_indice=False):
    config = carregar_config()
    if indices is None:
        indices = list(dict.fromkeys([config['camera_index'], 0, 1, 2, 3]))
    # 1ª passagem: busca câmera ativa com sinal de imagem real
    for idx in indices:
        cap = _abrir_camera(idx, config['largura_desejada'], config['altura_desejada'], permitir_preta=False)
        if cap is not None:
            print(f'[CAMERA] Conectada com sinal de video: {idx}')
            return (cap, idx) if retornar_indice else cap
    # 2ª passagem (fallback): aceita qualquer câmera que responder
    for idx in indices:
        cap = _abrir_camera(idx, config['largura_desejada'], config['altura_desejada'], permitir_preta=True)
        if cap is not None:
            print(f'[CAMERA] Conectada (fallback): {idx}')
            return (cap, idx) if retornar_indice else cap
    return (None, None) if retornar_indice else None


def trocar_camera(cap_atual, camera_idx_atual, largura=1280, altura=720, indices_max=4):
    indices_max = max(indices_max, camera_idx_atual + 1)
    for permitir_preta in (False, True):
        for step in range(1, indices_max):
            idx = (camera_idx_atual + step) % indices_max
            cap = _abrir_camera(idx, largura, altura, permitir_preta=permitir_preta)
            if cap is not None:
                if cap_atual is not None:
                    cap_atual.release()
                return cap, idx
    return cap_atual, camera_idx_atual


def decodificar_tecla(key_raw):
    """
    Decodifica com precisão códigos de 32 bits retornados por cv2.waitKeyEx.
    Resolve conflitos entre F12 e outras teclas especiais (setas, F1-F11).
    NUNCA trata 0 como F12.
    """
    if key_raw is None or key_raw in [-1, 255, 0]:
        return None, None

    # F12 em diversos backends
    if key_raw in [0x7B0000, 8060928, 123, 65481, 63247]:
        return "F12", None

    # Teclas F1 a F11
    func_keys = {
        0x700000: "F1", 0x710000: "F2", 0x720000: "F3", 0x730000: "F4",
        0x740000: "F5", 0x750000: "F6", 0x760000: "F7", 0x770000: "F8",
        0x780000: "F9", 0x790000: "F10", 0x7A0000: "F11",
        65470: "F1", 65471: "F2", 65472: "F3", 65473: "F4",
        65474: "F5", 65475: "F6", 65476: "F7", 65477: "F8",
        65478: "F9", 65479: "F10", 65480: "F11"
    }
    if key_raw in func_keys:
        return func_keys[key_raw], None

    # Setas
    if key_raw in [0x260000, 2490368, 65362]:
        return "UP", None
    if key_raw in [0x280000, 2621440, 65364]:
        return "DOWN", None
    if key_raw in [0x250000, 2424832, 65361]:
        return "LEFT", None
    if key_raw in [0x270000, 2555904, 65363]:
        return "RIGHT", None

    # Delete
    if key_raw in [0x2E0000, 3014656, 127, 65535]:
        return "DELETE", None


    # Teclas de controle
    controles = {
        27: ("ESC", None),
        13: ("ENTER", None),
        10: ("ENTER", None),
        9: ("TAB", None),
        8: ("BACKSPACE", None),
        26: ("CTRL_Z", None),
        32: ("SPACE", " "),
    }
    if key_raw in controles:
        return controles[key_raw]

    # Caracteres ASCII
    if 32 <= key_raw <= 126:
        return "CHAR", chr(key_raw)

    return None, None


# =============================================================================
# SONS PROCEDURAIS SEGUROS EM BACKGROUND (THREAD)
# =============================================================================
try:
    import winsound

    def _beep_bg(*beeps):
        """Toca uma sequência de beeps em thread de background."""
        if AUDIO_MUTED:
            return
        def _worker():
            for freq, dur in beeps:
                winsound.Beep(freq, dur)
        threading.Thread(target=_worker, daemon=True).start()

    def som_acerto():
        _beep_bg((988, 70), (1318, 110))

    def som_erro():
        _beep_bg((440, 90), (370, 90))

    def som_tick():
        _beep_bg((880, 40),)

    def som_vitoria():
        _beep_bg((523, 60), (659, 60), (784, 60), (1046, 60))

    def som_fim():
        _beep_bg((440, 90), (370, 90), (311, 90))

except ImportError:
    def som_acerto(): pass
    def som_erro(): pass
    def som_tick(): pass
    def som_vitoria(): pass
    def som_fim(): pass


# =============================================================================
# RODAPÉ PADRONIZADO CYBER-CLEAN (38px)
# =============================================================================
def desenhar_rodape(img, titulo_projeto, espelhar_video, extras=None):
    """Desenha o rodapé padronizado de 38px no fundo da imagem.
    
    Args:
        img: Imagem BGR
        titulo_projeto: Nome do projeto (ex: "MATH BLITZ")
        espelhar_video: Estado do espelhamento
        extras: Lista opcional de tuplas (texto, cor) para informações adicionais
    """
    h, w = img.shape[:2]
    foot_h = 38
    foot_roi = img[h - foot_h:h, 0:w]
    foot_bg = np.full(foot_roi.shape, (10, 12, 18), dtype=np.uint8)
    cv2.addWeighted(foot_bg, 0.88, foot_roi, 0.12, 0, foot_roi)

    cv2.putText(
        img, f"ADS * UNIMAR ABERTA | {titulo_projeto}", (20, h - 14),
        cv2.FONT_HERSHEY_DUPLEX, 0.46, (0, 255, 140), 1, cv2.LINE_AA
    )

    status_espelho = "LIGADO" if espelhar_video else "DESLIGADO"
    cor_espelho = (0, 255, 140) if espelhar_video else (0, 220, 255)
    cv2.putText(
        img, f"[ESPACO] Espelho: {status_espelho}", (365, h - 14),
        cv2.FONT_HERSHEY_DUPLEX, 0.44, cor_espelho, 1, cv2.LINE_AA
    )
import json
import time

CONFIG_PADRAO = {
    'camera_index': 0, 'largura_desejada': 1280, 'altura_desejada': 720,
    'espelhar_video': True, 'audio_muted': False, 'duracao_math_s': 45,
    'tela_cheia': False, 'upload_nuvem': False,
    'camera_ja_espelhada': False,
}


def carregar_config():
    config = dict(CONFIG_PADRAO)
    try:
        with open(os.path.join(os.path.dirname(__file__), 'stand_config.json'), encoding='utf-8') as f:
            dados = json.load(f)
        for chave, padrao in CONFIG_PADRAO.items():
            valor = dados.get(chave, padrao)
            if type(valor) is type(padrao):
                if isinstance(padrao, int) and not isinstance(padrao, bool):
                    minimo, maximo = (0, 9) if chave == 'camera_index' else (1, 4096)
                    if not minimo <= valor <= maximo:
                        continue
                config[chave] = valor
    except (OSError, ValueError, TypeError) as e:
        print(f'[CONFIG] Usando configuracao padrao: {e}')
    return config


AUDIO_MUTED = False
ATALHOS = {'0': 'AJUDA', '1': 'CAMERA', '2': 'TELA', '3': 'ESPELHO',
           '4': 'REINICIAR', '5': 'SOM', '6': 'ACAO', '7': 'MODO',
           '8': 'DESFAZER', '9': 'CALIBRACAO'}


def comando_stand(key_raw):
    cmd, char = decodificar_tecla(key_raw)
    # Numpad com Num Lock envia os mesmos caracteres que a fileira superior.
    return ATALHOS.get(char, cmd), char


def ajustar_frame(img):
    """Tela logica 1280x720 sem distorcer a proporcao da webcam."""
    h, w = img.shape[:2]
    escala = min(1280 / w, 720 / h)
    nw, nh = max(1, round(w * escala)), max(1, round(h * escala))
    tela = np.zeros((720, 1280, 3), dtype=np.uint8)
    x, y = (1280 - nw) // 2, (720 - nh) // 2
    tela[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh))
    return tela


def texto_ajustado(img, texto, origem, largura, escala=0.55, cor=(220, 225, 235), espessura=1):
    fonte = cv2.FONT_HERSHEY_DUPLEX
    tamanho = cv2.getTextSize(texto, fonte, escala, espessura)[0][0]
    if tamanho > largura:
        escala *= largura / tamanho
    cv2.putText(img, texto, origem, fonte, escala, cor, espessura, cv2.LINE_AA)


def janela_aberta(nome):
    try:
        return cv2.getWindowProperty(nome, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


class InterfaceStand:
    """Controles operacionais e apresentacao comuns as quatro atracoes."""
    def __init__(self, nome, titulo, camera_idx, extras=()):
        global AUDIO_MUTED
        self.config = carregar_config()
        self.nome, self.titulo, self.camera_idx = nome, titulo, camera_idx
        self.espelhar = self.config['espelhar_video']
        self.fullscreen = self.config['tela_cheia']
        self.ajuda = False
        self.extras = extras
        self.aviso = ''
        self.aviso_ate = 0
        self.falha_camera = False
        AUDIO_MUTED = self.config['audio_muted']
        cv2.namedWindow(nome, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(nome, 1280, 720)
        self.aplicar_tela()

    def aplicar_tela(self):
        cv2.setWindowProperty(self.nome, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)

    def ler(self, cap):
        ok, frame = cap.read()
        self.falha_camera = not ok or frame is None
        if self.falha_camera:
            return np.zeros((720, 1280, 3), np.uint8)
        return ajustar_frame(frame)

    def tratar(self, cmd, cap):
        global AUDIO_MUTED
        if cmd == 'AJUDA':
            self.ajuda = not self.ajuda
        elif cmd in ('TELA', 'TAB'):
            self.fullscreen = not self.fullscreen
            self.aplicar_tela()
        elif cmd == 'ESPELHO':
            self.espelhar = not self.espelhar
        elif cmd == 'SOM':
            AUDIO_MUTED = not AUDIO_MUTED
        elif cmd == 'CAMERA':
            cap, novo = trocar_camera(cap, self.camera_idx,
                                     self.config['largura_desejada'], self.config['altura_desejada'])
            self.aviso = ('Nenhuma outra camera disponivel' if novo == self.camera_idx
                          else f'Camera alterada: {novo}')
            self.camera_idx = novo
            self.aviso_ate = time.monotonic() + 3
        return cap

    def mostrar(self, img, detalhe=''):
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, h - 66), (w, h), (12, 14, 22), -1)
        cv2.line(img, (20, h - 66), (w - 20, h - 66), (0, 220, 255), 1)
        som = 'OFF' if AUDIO_MUTED else 'ON'
        espelho = 'ON' if self.espelhar else 'OFF'
        texto_ajustado(img, f'ADS / UNIMAR ABERTA  |  {self.titulo}', (22, h - 42), 520, cor=(0, 255, 140))
        texto_ajustado(img, f'CAM {self.camera_idx}  |  ESPELHO {espelho}  |  SOM {som}  {detalhe}',
                      (565, h - 42), w - 585, escala=0.45)
        texto_ajustado(img, '[0] Ajuda   [1] Camera   [2] Tela cheia   [3] Espelho   [4] Reiniciar   [5] Som   [6] Acao   [ESC] Sair',
                      (22, h - 16), w - 44, escala=0.49)
        if self.falha_camera or time.monotonic() < self.aviso_ate:
            aviso = 'Camera sem imagem. Reconecte ou pressione [1] para trocar.' if self.falha_camera else self.aviso
            cv2.rectangle(img, (260, h - 120), (1020, h - 76), (20, 28, 45), -1)
            texto_ajustado(img, aviso, (280, h - 91), 720, cor=(0, 220, 255))
        if self.ajuda:
            desenhar_retangulo_arredondado(img, (240, 115), (1040, 625), (12, 14, 22), (0, 220, 255), alpha=0.97)
            texto_ajustado(img, 'CONTROLES DO STAND', (280, 157), 710, 0.8, (0, 220, 255), 2)
            linhas = ['0  Abrir / fechar esta ajuda', '1  Trocar webcam   |   2  Tela cheia   |   3  Espelhar',
                      '4  Reiniciar sessao   |   5  Ligar / silenciar som',
                      '6 / ENTER  Acao principal   |   ESC  Sair',
                      'Numeros: fileira superior ou teclado numerico com Num Lock', *self.extras]
            for i, linha in enumerate(linhas):
                texto_ajustado(img, linha, (280, 203 + i * 36), 720, 0.51)
        cv2.imshow(self.nome, img)
        key = cv2.waitKeyEx(1)
        if not janela_aberta(self.nome):
            return 'ESC', None
        return comando_stand(key)
