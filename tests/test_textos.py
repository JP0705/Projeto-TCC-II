import re

from textos import METRICAS_DEF, TEXTOS, VARIAVEIS, texto

CHAVES = [
    "pergunta_pesquisa", "objetivo", "preco_vs_retorno", "limitacoes", "previsao_constante",
    "ind_bate_baseline", "ind_consistencia", "ind_acuracia", "ind_estabilidade",
    "ind_alpha_limite", "ind_coef_zerados", "fluxo_motor", "intro_preco", "armadilha",
    "intro_retorno", "intro_comparacao", "como_interagir", "agradecimento",
]


def test_textos_existem():
    assert set(CHAVES) == set(TEXTOS)
    for chave in CHAVES:
        assert texto(chave).strip(), chave


def test_textos_sem_numeros_de_resultado():
    """Permitidos: 50% (acaso), o gap/horizonte de 1 e o ano da referência bibliográfica."""
    permitidos = {"50%", "1", "1995"}
    for chave, valor in TEXTOS.items():
        numeros = {n.rstrip(".,") for n in re.findall(r"\d[\d.,]*%?", valor)}
        assert not numeros - permitidos, (chave, numeros - permitidos)


def test_textos_sem_restos_do_estudo_antigo():
    tudo = " ".join([*TEXTOS.values(), str(VARIAVEIS), str(METRICAS_DEF)])
    for termo in ("BNB", "XRP", "TCC §", "Fama", "FAMA", "retorno zero”"):
        assert termo not in tudo, termo


def test_variaveis_batem_com_o_motor():
    import cripto_regressao as motor

    listadas = {v.strip() for linha in VARIAVEIS for v in linha["Variáveis"].split(",")}
    assert listadas == set(motor.ALVOS["preco"]["variaveis"])
