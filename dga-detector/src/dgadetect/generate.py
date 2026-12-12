"""Synthetic domain generator shared by the data script and the tests.

Legit domains are modelled as dictionary words and pronounceable brandables.
DGA domains are drawn from several real-world family *styles*:

- ``random``  high-entropy alphanumeric (conficker / cryptolocker style)
- ``hex``     long hexadecimal strings
- ``numeric`` letter+digit soup
- ``dict``    concatenated dictionary words (matsnu / suppobox style)

The ``dict`` family is deliberately hard: those domains read almost like legit
brandables, so the model must learn sequence structure, not just entropy. Every
DGA style carries the label ``dga``; the family is kept only for reporting.
"""

from __future__ import annotations

import numpy as np

WORDS = (
    "able acid aged also area army away baby back ball band bank base bath bear beat "
    "bell best bird blue boat body bone book boot born boss both bowl bulk burn bush "
    "cake call calm camp card care cart case cash cell chat chip city club coal coat "
    "code cold come cook cool copy corn cost crew crop dark data date dawn days dead "
    "deal dear debt deep deer desk dial diet dirt dish dock dose down drop drug dual "
    "duke dust duty each earn ease east easy edge else even ever evil face fact fail "
    "fair fall farm fast fate fear feed feel feet fell file fill film find fine fire "
    "fish five flat flow folk food foot ford form fort four free frog fuel full fund "
    "gain game gate gear gift girl give glad goal goat gold golf good gray grew grid "
    "grow gulf hair half hall hand hang hard harm hate head heal heap hear heat held "
    "hero high hill hire hold hole holy home hope horn host hour huge hunt idea inch "
    "iron item jade jump jury keen keep kick kind king knee knot know lace lake land "
    "lane last late lawn lead leaf lean left lens less life lift like line link lion "
    "list live load loan lock long look loop lord lose loss lost love luck lung made "
    "mail main make male mall many mark mask mass mate meal mean meat meet melt menu "
    "mere mesh mild mile milk mill mind mine mint miss mist mode mood moon more moss "
    "most moth move much mule name navy near neat neck need nest news next nice nine "
    "node none noon norm nose note noun oath obey odds okay once only onto open oval "
    "oven over pace pack page paid pain pair palm park part pass past path peak pear "
    "peer pick pile pine pink pipe plan play plot plug plus poem poet pole poll pond "
    "pool poor port post pour pray prey pull pure push quiz race rack rail rain rank "
    "rare rate read real reef rely rent rest rice rich ride ring riot rise risk road "
    "rock role roll roof room root rope rose rule rush safe sage sail salt sand save "
    "scan seat seed seek self sell send ship shoe shop shot show side sign silk site "
    "size skin slip slot slow snap snow soft soil sold sole some song sort soul soup "
    "spin spot star stay stem step stir stop sure swim tail tale talk tall tank tape "
    "task team tech teen tell tend tent term test text than that then thin this tide "
    "tidy tile time tiny toll tone took tool torn tour town trap tree trim trip true "
    "tube tune turn twin unit upon urge used user vast verb very vest view vine void "
    "vote wage wait wake walk wall want ward warm wash wave weak wear week well west "
    "what when whom wide wife wild will wind wine wing wire wise wish with wolf wood "
    "wool word wore work yard yarn year zero zone zoom"
).split()

TLDS = (".com", ".net", ".org", ".info", ".io", ".co", ".biz", ".xyz")
DGA_FAMILIES = ("random", "hex", "numeric", "dict")
_CONS = "bcdfghjklmnpqrstvwxyz"
_VOW = "aeiou"


def gen_legit(rng: np.random.Generator) -> str:
    style = rng.random()
    if style < 0.5:  # one or two real words, maybe a digit
        n = int(rng.integers(1, 3))
        body = "".join(str(rng.choice(WORDS)) for _ in range(n))
        if rng.random() < 0.25:
            body += str(int(rng.integers(0, 100)))
    else:  # pronounceable brandable
        syl = int(rng.integers(2, 5))
        body = "".join(
            str(rng.choice(list(_CONS))) + str(rng.choice(list(_VOW))) for _ in range(syl)
        )
        if rng.random() < 0.3:
            body += str(rng.choice(list(_CONS)))
    if rng.random() < 0.15:  # occasional hyphen, as real brands do
        i = rng.integers(1, max(2, len(body)))
        body = body[:i] + "-" + body[i:]
    return body + str(rng.choice(TLDS))


def gen_dga(family: str, rng: np.random.Generator) -> str:
    if family == "random":
        alph = "abcdefghijklmnopqrstuvwxyz0123456789"
        n = int(rng.integers(12, 23))
        body = "".join(str(rng.choice(list(alph))) for _ in range(n))
    elif family == "hex":
        n = int(rng.integers(12, 20))
        body = "".join(str(rng.choice(list("0123456789abcdef"))) for _ in range(n))
    elif family == "numeric":
        n = int(rng.integers(10, 18))
        alph = "abcdefghijklmnopqrstuvwxyz0123456789"
        # digit-heavy: bias toward numbers
        body = "".join(
            str(rng.choice(list("0123456789")))
            if rng.random() < 0.55
            else str(rng.choice(list(alph)))
            for _ in range(n)
        )
    else:  # dict: concatenated words -> looks almost legit (the hard family)
        n = int(rng.integers(2, 4))
        body = "".join(str(rng.choice(WORDS)) for _ in range(n))
    return body + str(rng.choice(TLDS))


def gen_sample(rng: np.random.Generator) -> tuple[str, int, str]:
    """Return (domain, label, family). label 0=legit, 1=dga; family 'legit' for legit."""
    if rng.random() < 0.5:
        return gen_legit(rng), 0, "legit"
    fam = str(rng.choice(DGA_FAMILIES))
    return gen_dga(fam, rng), 1, fam
