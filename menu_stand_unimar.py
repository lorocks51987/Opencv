"""Hub do stand: selecao por setas, abertura por 6/ENTER, tela cheia por 2."""
import os
import subprocess
import sys
import cv2
import numpy as np
import stand_utils

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJETOS = [
    {'titulo': 'SNAKEDONUTS', 'tag': 'JOGUE COM O INDICADOR',
     'desc': 'Colete donuts, forme combos e supere o recorde. Evite o corpo e os fantasmas.',
     'script': os.path.join(SCRIPT_DIR, 'SnakeDonuts', 'main.py'), 'cor': (0, 255, 140)},
    {'titulo': 'PINTOR VIRTUAL', 'tag': 'DESENHE NO AR',
     'desc': 'Escolha cores com dois dedos, pinte com um e leve a arte por QR na rede do stand.',
     'script': os.path.join(SCRIPT_DIR, 'virtual_painter', 'VirtualPainter_Arcade.py'), 'cor': (255, 200, 0)},
    {'titulo': 'LABORATORIO LIBRAS', 'tag': 'EXPLORE POSES DO ALFABETO',
     'desc': 'Observe, pratique e soletre com poses calibradas. Demonstracao de IA, sem traducao.',
     'script': os.path.join(SCRIPT_DIR, 'libras', 'libras_stand_edition.py'), 'cor': (0, 220, 255)},
    {'titulo': 'MATH BLITZ', 'tag': 'CONTE COM AS DUAS MAOS',
     'desc': 'Resolva contas mostrando de zero a dez dedos. Acerte, acumule combos e bata o recorde.',
     'script': os.path.join(SCRIPT_DIR, 'finger_arcade', 'Finger_Arcade.py'), 'cor': (220, 120, 255)}
]


def render_menu(selecionado=0, mensagem='', ajuda=False):
    tela = np.zeros((720, 1280, 3), np.uint8)
    tela[:] = (12, 14, 22)
    stand_utils.texto_ajustado(tela, 'ADS / UNIMAR ABERTA', (60, 48), 1120, 0.6, (0, 220, 255))
    stand_utils.texto_ajustado(tela, 'EXPERIMENTE A VISAO COMPUTACIONAL', (60, 91), 1160, 1.0, (255,255,255), 2)
    for i, projeto in enumerate(PROJETOS):
        y = 120 + i * 127
        ativo = i == selecionado
        stand_utils.desenhar_retangulo_arredondado(tela, (60, y), (1220, y+109),
            (24, 30, 42) if ativo else (17, 20, 29), projeto['cor'] if ativo else (50,55,70),
            alpha=1.0, espessura_borda=2 if ativo else 1)
        cv2.rectangle(tela, (60,y), (68,y+109), projeto['cor'], -1)
        stand_utils.texto_ajustado(tela, projeto['titulo'], (88,y+34), 650, 0.78, projeto['cor'], 2)
        stand_utils.texto_ajustado(tela, projeto['tag'], (88,y+59), 950, 0.43, (170,180,195))
        stand_utils.texto_ajustado(tela, projeto['desc'], (88,y+88), 1095, 0.48)
        if ativo:
            stand_utils.texto_ajustado(tela, '[6 / ENTER] ABRIR', (965,y+35), 220, 0.55, projeto['cor'])
    stand_utils.texto_ajustado(tela, mensagem, (60,651), 1160, 0.49, (0,190,255))
    stand_utils.texto_ajustado(tela, 'SETAS: escolher   [6 / ENTER] Abrir   [2] Tela cheia   [0] Ajuda   [ESC] Sair',
                              (60,693),1160,0.58)
    if ajuda:
        stand_utils.desenhar_retangulo_arredondado(tela,(250,215),(1030,505),(12,14,22),(0,220,255),alpha=0.98)
        for i,linha in enumerate(['CONTROLES NAS ATRACOES', '1 Camera / 2 Tela cheia / 3 Espelho',
                                  '4 Reiniciar / 5 Som / 6 Acao principal',
                                  '0 Ajuda / ESC Voltar ao menu', 'Libras: 7 Modo / 8 Desfazer / 9 Calibracao']):
            stand_utils.texto_ajustado(tela,linha,(290,265+i*46),700,0.64)
    return tela


def executar_projeto(caminho_script):
    if not os.path.isfile(caminho_script):
        return 'Arquivo do projeto nao encontrado.'
    try:
        resultado = subprocess.run([sys.executable,caminho_script],cwd=SCRIPT_DIR)
        return '' if resultado.returncode == 0 else 'O projeto encontrou um erro. Consulte o terminal para detalhes.'
    except OSError as e:
        print(f'[ERRO] {e}')
        return 'Nao foi possivel iniciar o projeto. Consulte o terminal.'


def main():
    nome = 'ADS / UNIMAR ABERTA - Escolha uma experiencia'
    fullscreen = stand_utils.carregar_config()['tela_cheia']
    selecionado, ajuda, mensagem = 0, False, ''
    def abrir_janela():
        cv2.namedWindow(nome, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(nome,1280,720)
        cv2.setWindowProperty(nome,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    abrir_janela()
    try:
        while True:
            cv2.imshow(nome,render_menu(selecionado,mensagem,ajuda))
            cmd,_ = stand_utils.comando_stand(cv2.waitKeyEx(30))
            if cmd == 'ESC' or not stand_utils.janela_aberta(nome):
                break
            if cmd in ('UP','DOWN'):
                selecionado = (selecionado + (1 if cmd == 'DOWN' else -1)) % len(PROJETOS)
            elif cmd in ('TELA','TAB'):
                fullscreen = not fullscreen
                abrir_janela()
            elif cmd == 'AJUDA':
                ajuda = not ajuda
            elif cmd in ('ACAO','ENTER'):
                cv2.destroyAllWindows()
                mensagem = executar_projeto(PROJETOS[selecionado]['script'])
                abrir_janela()
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
