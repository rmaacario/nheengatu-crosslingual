# Contato linguístico nos recursos de distância tipológica: levantamento

Compilação do que foi verificado em 2026-08-09 sobre o URIEL, o URIEL+ e a
literatura de seleção de língua-fonte. Material para a tese, não para o paper
do LaTeLL.

**Método.** Os PDFs foram lidos integralmente onde indicado, e buscados por
termo onde indicado. A busca por termo cobriu: *contact, areal, sprachbund,
borrow, loanword, convergen, substrat, superstrat, diffusion, creole, pidgin*.
Onde a busca acusou ocorrência, o trecho foi lido em contexto para separar uso
substantivo de falso positivo.

---

## 1. A lacuna, trabalho por trabalho

| trabalho | ano | veículo | pág. | contato | como foi checado |
|---|---|---|---|---|---|
| Littell et al., URIEL/lang2vec | 2017 | EACL | 7 | 0 no corpo | lido na íntegra |
| Lin et al., LangRank | 2019 | ACL | 11 | 0 | 4 pág. lidas + busca |
| Toossi et al., reprodutibilidade | 2024 | NAACL SRW | 9 | 0 | busca |
| Khan et al., URIEL+ | 2025 | COLING | 16 | só descreve métrica externa | seções lidas + busca |
| Rice et al. | 2025 | LM4UC | 10 | 0 (1 falso positivo) | busca |
| Ng et al., modalidades | 2026 | EACL SRW | 21 | motivação e limitação | lido na íntegra |
| Shipton et al., cobertura | 2026 | LREC | 15 | motivação e limitação | lido na íntegra |

Nove anos, sete trabalhos. Nenhum codifica contato como variável.

---

## 2. Littell et al. 2017 — o recurso original

Quatro tipos de vetor, seção 3: **tipológicos** (sintaxe, fonologia,
inventário), **filogenia** (`fam`), **geografia** (`geo`), **identidade**
(`id`). Contato não é um deles.

Fontes: WALS, PHOIBLE, Ethnologue, Glottolog, SSWL. Nenhuma é base de contato.

A imputação, seção 4:

> "By taking an average of genetic, geographical, and feature distances between
> languages, and calculating a weighted 10-nearest-neighbors classification, we
> can predict feature missing values with an accuracy of 92.93% in 10-fold
> cross-validation."

Os vizinhos são escolhidos por genealogia, geografia e semelhança de traços.
Não há critério que possa reconhecer divergência por contato.

Tabela 3, cobertura: `syntax_wals` cobre 1.808 línguas a 44% de preenchimento;
`syntax_knn` cobre 7.970 a 100%. A diferença é toda predição.

A nota de rodapé 5 antecipa o modo de falha, no sentido inverso ao do nheengatu:

> "This principle cannot be trusted absolutely, of course—Slovak is in close
> geographic proximity to Hungarian, a very different language in many
> respects—but nonetheless there is almost always some information from which
> we can make a good guess at missing features."

Eles temem que a geografia sugira semelhança onde não há. O caso do nheengatu é
o espelho: a genealogia impõe semelhança com o tupinambá e apaga a convergência
com o português.

*Areal* aparece uma vez no PDF, como título do Daumé III 2009 na bibliografia.

---

## 3. Lin et al. 2019 — LangRank

Seção 3.2, *Dataset-independent Features*, lista as seis distâncias do URIEL e
é a lista completa: geográfica, genética, de inventário, sintática, fonológica,
e featural (combinação das cinco). Contato não está.

O resumo enumera os fatores considerados: *"phylogenetic similarity, typological
properties, lexical overlap, or size of available data"*.

Definição da geográfica, confirmada por leitura:

> "The orthodromic distance between the languages on the surface of the earth,
> divided by the antipodal distance, based primarily on language location
> descriptions in Glottolog"

**Ressalva importante.** A seção 3.1, *dataset-dependent features*, inclui
**word overlap** e **subword overlap**. Empréstimo lexical aumenta sobreposição
de tipos, então esses traços captam parte do efeito de contato. Mas: são
estatísticas de corpus, exigem os dados em mãos, e alcançam só a superfície
lexical — não a convergência construcional.

A formulação defensável da lacuna é, portanto: *o único traço do LangRank que
capta contato o capta no nível lexical, que é justamente onde os experimentos
mostram que a transferência falha.*

---

## 4. Toossi et al. 2024 — auditoria do URIEL

> "Our analysis reveals URIEL's ambiguity in calculating language distances and
> in handling missing values. Moreover, we find that URIEL does not provide any
> information about typological features for **31% of the languages** it
> represents, undermining the reliability of the database, particularly on
> low-resource languages."

> "for the kNN aggregation, the missing values are predicted based on languages
> similar in terms of genetic, geographic and featural distances. **It is
> unclear how aggregation is done for kNN**, as the details are omitted from
> the URIEL paper."

Mesmo grupo do URIEL+ (Doğruöz, Lee). Nove páginas auditando o que falta no
URIEL, e contato não é listado como coisa faltante.

---

## 5. Khan et al. 2025 — URIEL+ (COLING)

Amplia cobertura para 2.858 línguas de poucos recursos integrando cinco bases
novas. Mantém as mesmas modalidades.

A única menção substantiva a contato descreve uma métrica **externa**, o
coeficiente de Gower modificado (Gd) de Hammarström & O'Connor 2013:

> "This metric weights scores based on both predictable and idiosyncratic
> traits, while accounting for dependencies and historical contact."

O URIEL+ não a implementa — é **comparado contra ela**, seção 5, estudo de caso
sobre línguas ístmico-colombianas. Resultado, Tabela 6:

```
correlação de Kendall com Gd
  URIEL    −0.05
  URIEL+    0.19      (p = 0.307, não significativo)
```

> "The p-value was found to be 0.307 which is not statistically significant at
> the 0.05 level."

**Este é o achado mais forte do levantamento.** Os próprios autores mediram o
alinhamento das distâncias do URIEL com uma métrica sensível a contato
histórico, em línguas sul-americanas, e encontraram correlação nula. O URIEL+
melhora para 0,19, e a melhora não é significativa.

---

## 6. Rice et al. 2025

Compara URIEL e Grambank como fonte de traços sintáticos para ranquear língua-fonte.

> "We use URIEL vectors that have been **pre-imputed by Littell et al. (2017)
> using k-nearest-neighbors**."

> "WALS has incomplete genealogical coverage and **over 80% missing data**."

> "Rankers leveraging **Grambank syntactic features outperform those trained
> with URIEL syntactic features** in ranking biLSTMs and XLM-R on average,
> suggesting that the typological information captured by Grambank may be more
> informative for selecting a transfer language."

Um trabalho já citado no paper do LaTeLL demonstra que o Grambank rende mais que
o URIEL nesta tarefa.

---

## 7. Ng et al. 2026 — modalidades (EACL SRW)

Três modalidades: geografia (distribuição de falantes, Earth Mover's Distance),
genealogia (embeddings hiperbólicos), tipologia (variável latente). Contato não
é modalidade.

Seis ocorrências de *contact*, em três funções.

Como justificativa para trocar ponto por distribuição:

> "Representing a language with a single point ignores effects from language
> contact, arising from multi-country speaker populations shaped by
> globalization and migration."

Como hipótese não testada — note o verbo:

> "**We hypothesize** that tasks highly sensitive to language contact and
> lexical borrowing... benefit most from our speaker distribution model."

Como limitação admitida:

> "the transferability of syntax may be influenced more by recent, horizontal
> contact phenomena or **areal features not captured by vertical descent
> alone**."

---

## 8. Shipton et al. 2026 — cobertura (LREC)

Acrescenta vetores de escrita (7.488 línguas), integra 18.710 línguas do
Glottolog, estende imputação por linhagem a 26.449.

Esparsidade, seção 4.2:

> "the high sparsity in typological vectors is consistent in URIEL+ across types
> (**78%−92%**)"

> "data sparsity is skewed, as sparsity in **LRLs (84%)** is substantially
> higher than in MRLs (56%) and HRLs (51%)"

E o remédio não alcança quem mais precisa:

> "sparsity reductions are **minimal in syntax vectors and for LRLs**, where
> sparsity was highest originally."

**A limitação declarada, página 10 — a mais relevante para esta tese:**

> "our expanded lineage imputation operates on the heuristic that dialects share
> features with their parent languages. While broadly effective, this assumption
> can be flawed. A dialect may have evolved a unique feature or, **through
> language contact, lost a feature that its parent retained**. In such cases,
> the imputation would be incorrect, adding a faulty data point that could
> negatively impact downstream tasks."

O nheengatu é exatamente esse caso: língua tupi-guarani que, por contato com o
português, divergiu do que o tupinambá retinha.

Contato também reaparece como justificativa para os vetores de escrita:

> "shared scripts often reflect historical or cultural contact between
> genetically distant languages... An encoding of these relationships is missing
> in URIEL+, but it is important for cross-lingual transfer."

*(O "these relationships" é ambíguo — pode referir-se às relações de escrita.
Citar a frase inteira, não parafrasear.)*

Reprodutibilidade, nas Limitações:

> "We could not perfectly replicate the baseline imputation quality results from
> URIEL+, despite running the same code provided by (Khan et al., 2025)"

E o tempo de execução, que confirma a rodada local:

> "adding 18,710 languages from Glottolog to URIEL+ ... substantially increases
> the time required to integrate all linguistic data sources in URIEL+ (e.g.
> **from a few minutes to often around an hour**)."

---

## 9. Medições próprias

Scripts: `uriel_official_distances.py` (URIEL) e `urielplus_distances.py`
(URIEL+). Saídas em `results/`.

**URIEL, precisão cheia** (`distances.zip`, 263 MB, baixado de
`cs.cmu.edu/~aanastas/files/distances.zip`; a matriz que vem no pacote,
`distances2.zip`, é arredondada):

```
                 genética   sintática   geográfica
por-yrl           1.0000      0.6128      0.3855
spa-yrl           1.0000      0.5588      0.3952
por-spa           0.2667      0.3983      0.0156
```

**URIEL+, pipeline completo** (seis bases, `softimpute`, ordem do `demo.py`
oficial, 61 min):

```
                português   espanhol   tupinambá   guarani_py
genetic            1.0000     1.0000      0.0000       0.6545
syntactic          0.6113     0.6649      0.5403       0.7078
geographic         0.2936     0.3000      0.1520       0.1274
featural           0.5913     0.6203      0.4744       0.6348
inventory          0.4892     0.5065      0.2817       0.5378
phonological       0.4121     0.5922      0.3445       0.5207

português–espanhol: sintática 0.3782
```

**O que muda entre as duas versões:**

```
sintática ao nheengatu    URIEL 2017    URIEL+ 2025    variação
português                    0.6128        0.6113        −0.002
espanhol                     0.5588        0.6649        +0.106
```

O português não se move. O espanhol se afasta. No URIEL o espanhol é o mais
próximo por 0,054; no URIEL+ o português é o mais próximo por 0,054. O sinal
inverte e a magnitude se conserva.

A causa é a imputação: no URIEL o nheengatu tem 0 de 103 traços sintáticos
observados, e o k-NN o aproxima dos vizinhos genealógicos. O Grambank fornece
183 traços observados de 196, e a proximidade imputada com o espanhol
desaparece.

**Cobertura do nheengatu:**

```
              URIEL 2017        URIEL+ 2025
sintaxe       0 de 103          183 de 196 (Grambank)
fonologia     0 de 28           187 traços (SAPHON)
genealogia    vetor esparso     Tupian → Maweti-Guarani → Tupi-Guarani III
coordenadas   ponto único       1,045 / −66,96 (alto Rio Negro)
```

### 9.1 A distância sintática do URIEL para o nheengatu é marcador, não medida

O Toossi et al. 2024, seção 3.1, infere como o URIEL trata vetor ausente:

> "If every value in a feature vector is missing, replace it with a vector of
> the same length containing only 1's."

E observa: *"all empty vectors are considered identical for distance purposes."*

O `syntax_union` do nheengatu é vazio — 0 de 103 em WALS, SSWL e Ethnologue.
Testamos a consequência:

```
distância sintática do português a línguas de syntax_union vazio
  aap  adc  adw  ake  ako  ame  anb  api  aqz  ark  ash  asn  yrl
 0.61 0.61 0.61 0.61 0.61 0.61 0.61 0.61 0.61 0.61 0.61 0.61 0.61

distância sintática do espanhol às mesmas
 0.56 para todas, inclusive yrl
```

Constante. **O valor 0,61 não mede o nheengatu** — é a distância do português a
um marcador, compartilhada por todas as 1.251 línguas sem dado tipológico no
URIEL. O mesmo vale para o 0,56 do espanhol. A comparação "0,56 contra 0,61"
compara duas línguas românicas contra o mesmo vetor de preenchimento, e não
contém informação sobre o alvo.

Reprodutível em dez segundos:

```bash
./l2v/bin/python -c "
import lang2vec.lang2vec as l2v
for lg in ['aap','adc','adw','ake','yrl']:
    print(lg, l2v.distance('syntactic','por',lg))"
```

Por dimensão, no URIEL:

```
sintática      marcador   constante por língua-fonte
fonológica     marcador   por-yrl = 0.0002
featural       quase      só assume 0.6 ou 0.7
inventário     REAL       varia; PHOIBLE/SAPHON cobre o nheengatu
geográfica     REAL       varia; vem de coordenadas
genética       real       grosseira: 1.0 = não aparentadas
```

**No URIEL+ o problema não existe.** Mesmo teste, valores distintos por língua —
0.7540, 0.7393, 0.7267, 0.7890, 0.6103, e 0.6113 para o nheengatu. São medições
sobre os 183 traços observados do Grambank.

```
                    URIEL 2017          URIEL+ 2025
por-yrl sintática   0.6100 marcador     0.6113 medição
spa-yrl sintática   0.5600 marcador     0.6649 medição
```

O 0,61 sobrevive por coincidência: marcador e medição arredondam igual. O 0,56
não sobrevive.

### 9.2 O espanhol não está no Grambank

Cobertura no `grambank_data.csv` do URIEL+ (2.467 códigos):

```
nheengatu  nhen1239   PRESENTE   183 traços reais de 196
português  port1283   PRESENTE   195 traços reais de 196
tupinambá  tupi1273   PRESENTE   165 traços reais de 196
espanhol   stan1288   AUSENTE
```

Varredura completa: das 49 entradas do Glottolog cujo nome contém *Spanish* ou
*Castilian* — Spanish, Old Spanish, Latin American Spanish, Mexican, Andean,
Caribbean, Castilian, e as demais variedades — **nenhuma está no Grambank**.
(`stan1290`, que está presente, é o francês.)

Consequência para o Experimento 5 da tese: no URIEL+, a distância
português–nheengatu tem dado observado dos dois lados; a distância
espanhol–nheengatu tem dado observado só do lado do nheengatu, e o lado
espanhol vem das demais bases mais imputação.

Isso não invalida a comparação — o lado do nheengatu, que era o problema no
URIEL, passou a ser observado. Mas as duas fontes não têm qualidade de dado
equivalente, e convém declarar isso antes que alguém aponte.

**Anomalias a evitar.** A distância genética do URIEL dá 1,0 entre `grn`
(guarani macrolíngua) e `gug` (guarani paraguaio) — duas variedades da mesma
língua. Dá 1,0 entre `grn` e `yrl`, mas 0,25 entre `tpn` e `yrl`, que é
sensato. O vetor de família do `grn` tem 2 ramos ativos de 3.718, e o `grn` não
tem glottocode no mapa do URIEL+. Para controle genealógico, usar `tpn`
(tupinambá) ou `gug`, não `grn`. No URIEL+, `tpn`–`yrl` dá 0,0000, que também
não é medida plausível entre ancestral e descendente.

---

## 10. Problemas de instalação encontrados

Registrados na [issue #11](https://github.com/LeeLanguageLab/URIELPlus/issues/11)
do repositório.

O `lang2vec` do PyPI não expõe `distance()`; é preciso instalar do repositório
oficial, e com `setuptools<81`, porque a 81 removeu o `pkg_resources`.

O `urielplus` 1.2 do PyPI vem sem `duplicate_feature_sets.json` e
`resource_languages.json`; sem eles `integrate_databases()` quebra no Grambank
com `FileNotFoundError`. Ambos precisam ser baixados do GitHub. Outros usuários
relatam falhas de instalação nas issues [#2](https://github.com/LeeLanguageLab/URIELPlus/issues/2)
e [#4](https://github.com/LeeLanguageLab/URIELPlus/issues/4).

O URIEL+ não publica matriz de distância pré-computada, ao contrário do URIEL.
Cada usuário reconstrói localmente, com TensorFlow.

---

## 11. O que não foi verificado

A busca por termo cobre onze palavras. Um trabalho que tratasse contato sem usar
nenhuma delas não teria sido detectado — improvável, mas é o limite do método.

Do Lin et al. 2019 foram lidas quatro páginas de onze; o restante é experimentos
e resultados, e foi coberto só por busca.

Do Toossi et al. 2024 e do Rice et al. 2025 foram lidos trechos, não a íntegra.

A EMD do Ng et al. 2026 não foi computada: exige contagem de falantes por país
do Ethnologue, que é paga, e os autores registram o problema de
reprodutibilidade nas Limitações.

---

## 12. Consequências

**Para o paper do LaTeLL:** nenhuma. Ele cita Littell et al. 2017 e reporta os
números do URIEL corretamente.

**Para a tese:** a lacuna deixa de ser afirmação e passa a ser demonstração, com
sete trabalhos verificados. Além disso:

O argumento de que os vetores tipológicos do nheengatu são imputados não é
observação própria — está publicado no Toossi et al. 2024 e no Rice et al. 2025.

A afirmação de que o URIEL não alinha com medidas sensíveis a contato é
resultado dos próprios autores do URIEL+: correlação de −0,05 com o Gd.

A afirmação de que a imputação falha em línguas de contato é limitação declarada
no Shipton et al. 2026.

Com dado observado do Grambank, o português é mais próximo do nheengatu que o
espanhol em cinco das seis distâncias. Como as duas fontes estão a 0,38 entre si
e ambas a mais de 0,61 do nheengatu, a assimetria não tem explicação
genealógica.

**Leitura pendente:** Hammarström & O'Connor 2013, a métrica que trata contato e
com a qual o URIEL não se alinha. É o ponto de partida natural para uma
representação de contato.
