"""Public Nitro R11 router for the 3-repo RDW-Hybrid stack.

Derived from the promoted 2026-12-26 production router (SWE lane pinning with 0
mid-trajectory lane flips, warm-start cuwarm1 contract bank, GPQA/AIME lane split),
restricted to the public allowlist, with every return value filtered through
PUBLIC_BANKS so `hybrid` serving never selects a missing or non-public bank.
"""
import json
import re
from pathlib import Path

PY_BANK = 'python09'
CUAD_BANK = 'cuwarm1'
# Only PUBLIC_BANKS lanes are ever returned.
FALLBACK_BANK = 'r11'

# Public native banks shipped in Nitro-Specialists-R11 native_banks/ (plus r11 = base).
PUBLIC_BANKS = frozenset({
    'r11', 'all',
    'python09', 'cuwarm1', 'portable', 'switch', 'route', 'reason09',
    'chrono09', 'detail09', 'detail09early', 'fusion09', 'fusion09early',
    'ground09', 'ground09early',
})

aliases = {
    'math': 'aime', 'science': 'gpqa', 'code': 'swe', 'python': 'swe',
    'contract': 'cuad', 'image': 'vision_image', 'video': 'vision_video',
    'tools': 'portable', 'routing': 'route',
}

_EXPLAIN = re.compile(
    r'^\s*(?:please\s+)?(?:explain|describe|define|compare|why\b|what (?:does|is (?:an? |the (?:meaning|difference)))|how (?:do|does)\b)',
    re.I,
)
_CODE_ACTION = re.compile(r'\b(?:write|implement|debug|fix|refactor|optimize|test|create|generate|show|provide)\b')
_CHOICES = re.compile(r'(?<!\w)a[.)]\s.+?(?<!\w)b[.)]\s', re.S)
_MATH_INTENT = re.compile(
    r'\b(?:how many|how much|solve|find|evaluate|compute|calculate|determine|count|sum|what (?:is|are)|at (?:which|what)|minimi[sz]e|maximi[sz]e|give the)\b'
)
_MATH_TERMS = re.compile(
    r'\b(?:integers?|digits?|numbers?|primes?|multiples?|divisors?|modulo|remainders?|divisible|factors?|common multiple|sets?|subsets?|permutations?|combinations?|sequences?|series|arrangements?|orders?|paths?|ways?|pairs?|triples?|strings?|probability|odds|expected value|area|perimeter|volume|sides?|angles?|sum|product|difference|total|minimum|maximum|largest|smallest|least|greatest|profit|cost|average|mean|median|ratio|percent|rate|distance|minutes?|seconds?|hours?|ranks?|vertices|triangles?|rectangles?|polygons?)\b'
)
_AIME_GUARD = re.compile(r'\b(?:aime|000\s*(?:to|–|-)\s*999|0\s*(?:to|–)\s*999|between\s+0\s+and\s+999)\b', re.I)
_SCIENCE_MC_TERMS = re.compile(
    r'\b(?:physics|quantum|electron|photon|proton|neutron|molecule|molecular|chemistry|chemical|reaction|enzyme|protein|dna|rna|'
    r'cell|membrane|orbital|spin|wavelength|spectro|thermodynamic|entropy|enthalpy|relativity|astrophys|star|planet|galaxy|'
    r'biology|biolog|organism|gene|neuron|synapse|acid|ion|plasma|superconductor|semiconductor|catalyst|oxidation|reduction)\b',
    re.I,
)
_GPQA_MC_EXPLICIT = re.compile(r'\b(?:gpqa|graduate[- ]level (?:physics|chemistry|biology))\b', re.I)
_CONTRACT_CONTEXT = re.compile(
    r'\b(?:contract|agreement|lease|nda|msa|subcontract|license agreement|indemnification|governing law|liability cap|non-disclosure)\b',
    re.I,
)
_LEGAL_ISSUE_TERMS = re.compile(
    r'\b(?:governing law|liability cap|limitation of liability|indemnif\w*|termination for (?:convenience|cause)|confidentiality|force majeure|liquidated damages|non-compete|warrant(?:y|ies)|breach of contract|exclusive remedy|exculpatory)\b',
    re.I,
)
_AGENT_CONTROL_USER = re.compile(
    r'^\s*(?:your previous response reached the output token limit|\[context compaction\]|context compaction|please continue|continue(?:\.|\s*$)|keep going|try again|you have not (?:issued|produced)|format error)',
    re.I,
)
_PYTHON_STRONG = re.compile(
    r'(?:def [a-z_]|pytest|python (?:function|solution|code|program|script|class|module|method)|write a function|implement a function|python implementation|write .*python|implement .*python|fix .*python|traceback\s*\()',
    re.I,
)
_SWE_SYSTEM = ('interact with a computer shell', 'solve programming tasks')


def _content(m):
    c = m.get('content', '')
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return ' '.join(p.get('text', '') for p in c if isinstance(p, dict))
    return ''


def normalize(q):
    d = dict(q)
    if not d.get('messages'):
        raw = d.get('input', d.get('prompt', ''))
        if isinstance(raw, list) and any(isinstance(m, dict) and m.get('role') == 'user' for m in raw):
            msgs = [m for m in raw if isinstance(m, dict) and m.get('role')]
        else:
            msgs = [{'role': 'user', 'content': raw}]
        d['messages'] = msgs
    if d.get('instructions') or d.get('system'):
        d['messages'] = [{'role': 'system', 'content': d.get('instructions') or d.get('system')}] + d['messages']
    if not d.get('reasoning_effort') and isinstance(d.get('reasoning'), dict):
        d['reasoning_effort'] = d['reasoning'].get('effort')
    return d


def load_routes():
    p = Path(__file__).resolve().parent / 'release_routes_public.json'
    return json.loads(p.read_text())


def select(q, lane, explicit, routes=None):
    """Resolve an explicit specialist or named task lane to a public bank."""
    routes = routes if routes is not None else load_routes()
    if explicit and explicit != 'auto':
        return explicit if explicit in PUBLIC_BANKS else FALLBACK_BANK
    if lane in (None, '', 'auto'):
        return 'auto'
    lane = aliases.get(lane, lane)
    if lane in PUBLIC_BANKS:
        return lane
    v = routes.get(lane, FALLBACK_BANK)
    return v if v in PUBLIC_BANKS else FALLBACK_BANK


def high_math(q, text):
    reasoning = q.get('reasoning') or {}
    effort = q.get('reasoning_effort') or (reasoning.get('effort') if isinstance(reasoning, dict) else None)
    if effort not in ('high', 'xhigh') or (q.get('chat_template_kwargs') or {}).get('enable_thinking') is False:
        return False
    if ('a.' in text and 'b.' in text and 'c.' in text and 'd.' in text) or _CHOICES.search(text[:4096]):
        return False
    if _EXPLAIN.match(text) and not re.search(r'\b(?:solve|compute|calculate|evaluate|find|determine)\b', text):
        return False
    if 'json' in text and ('sku' in text or 'inventory' in text):
        return False
    if (text.count('$') >= 2 and not re.search(r'[$][0-9]+[.,]?[0-9]* (?:and|or|to|per|each)', text)) or re.search(
        r'(solve for|compute the|calculate the|positive integer|real numbers?|polynomial|divisible by|remainder when|expected (?:number|value|area)|probability (?:that|of)|triangle|equation|integral of|derivative of|[0-9] *[+*/^=] *[0-9])',
        text,
    ):
        return True
    sample = text[:8192]
    return bool(_MATH_INTENT.search(sample) and _MATH_TERMS.search(sample) and re.search(r'\d+\D+\d', sample))


def is_swe_context(system, user_texts):
    s = system.lower()
    if any(marker in s for marker in _SWE_SYSTEM):
        return True
    return any('<pr_description>' in u for u in user_texts[:3])


def _choose_inner(q, frames, video):
    d = normalize(q)
    messages = d.get('messages', [])
    system = ' '.join(_content(m) for m in messages if m.get('role') in ('system', 'developer'))
    user_texts = [_content(m) for m in messages if m.get('role') == 'user']
    user_texts = [u for u in user_texts if u and not _AGENT_CONTROL_USER.match(u)]
    text = (user_texts[-1] if user_texts else str(q.get('input', ''))).lower()
    system_l = system.lower()

    if frames or video:
        if video or frames > 1:
            if any(x in text for x in ('chronological', 'timeline', 'first and last', 'which happened first')):
                return 'chrono09'
            return 'fusion09'
        if any(x in text for x in ('bounding box', 'coordinates of', 'localize', 'point to')):
            return 'ground09early'
        if any(x in text for x in ('combine the', 'cross-reference', 'compare the chart')):
            return 'fusion09'
        return 'detail09'

    if is_swe_context(system, user_texts):
        return PY_BANK
    if q.get('tools'):
        return 'all'
    # Public stack routes directory-style prompts to the base model.
    if 'directory lookup' in system_l:
        return FALLBACK_BANK
    if 'skill' in system_l and ('select' in system_l or 'choose' in system_l):
        return 'portable' if 'catalog' in system_l else 'all'
    if 'route' in system_l and ('json' in system_l or 'choose' in system_l):
        return 'all'

    if 'contract excerpt' in text or ('clause' in text and 'agreement' in text):
        return CUAD_BANK
    if _LEGAL_ISSUE_TERMS.search(text) and _CONTRACT_CONTEXT.search(text):
        return CUAD_BANK

    if not _EXPLAIN.match(text) or _CODE_ACTION.search(text) or '```' in text or 'traceback (' in text:
        if _PYTHON_STRONG.search(text):
            return PY_BANK
        if 'python' in text and ('assert ' in text or '```' in text):
            return PY_BANK

    if _AIME_GUARD.search(text):
        return FALLBACK_BANK

    is_mc = bool(_CHOICES.search(text[:4096])) or all(k in text for k in ('a.', 'b.', 'c.', 'd.'))
    if (is_mc and _SCIENCE_MC_TERMS.search(text)) or _GPQA_MC_EXPLICIT.search(text):
        return 'all'
    if high_math(d, text):
        return 'all'
    if 'json' in text and ('sku' in text or 'inventory' in text):
        return 'all'
    return FALLBACK_BANK


def choose(q, frames=0, video=False):
    out = _choose_inner(q, frames, video)
    return out if out in PUBLIC_BANKS else FALLBACK_BANK
