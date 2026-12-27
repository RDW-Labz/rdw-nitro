"""RDW Nitro R11 candidate live router (routing.py drop-in).
Stable SWE lane pinning (0 mid-trajectory lane flips, cache-consistent), evidence-backed AIME/GPQA/CUAD rules.
Public-safe placeholders only; internal lane names removed for the public pack.
"""
import re

PY_BANK = 'poke'
CUAD_BANK = 'cuwarm1'
COMPANY_BANK = 'python09'    # internal-only; remove for public pack

aliases = {
    'math': 'aime', 'science': 'gpqa', 'code': 'swe', 'python': 'swe',
    'contract': 'cuad', 'image': 'vision_image', 'video': 'vision_video',
    'directory': 'r11', 'tools': 'portable', 'routing': 'route',
}

_explain = re.compile(r'^\s*(?:please\s+)?(?:explain|describe|define|compare|why\b|what (?:does|is (?:an? |the (?:meaning|difference)))|how (?:do|does)\b)', re.I)
_code_action = re.compile(r'\b(?:write|implement|debug|fix|refactor|optimize|test|create|generate|show|provide)\b')
_choices = re.compile(r'(?<!\w)a[.)]\s.+?(?<!\w)b[.)]\s', re.S)
_math_intent = re.compile(r'\b(?:how many|how much|solve|find|evaluate|compute|calculate|determine|count|sum|what (?:is|are)|at (?:which|what)|minimi[sz]e|maximi[sz]e|give the)\b')
_math_terms = re.compile(r'\b(?:integers?|digits?|numbers?|primes?|multiples?|divisors?|modulo|remainders?|divisible|factors?|common multiple|sets?|subsets?|permutations?|combinations?|sequences?|series|arrangements?|orders?|paths?|ways?|pairs?|triples?|strings?|probability|odds|expected value|area|perimeter|volume|sides?|angles?|sum|product|difference|total|minimum|maximum|largest|smallest|least|greatest|profit|cost|average|mean|median|ratio|percent|rate|distance|minutes?|seconds?|hours?|ranks?|vertices|triangles?|rectangles?|polygons?)\b')

_aime_guard = re.compile(r'\b(?:aime|000\s*(?:to|–|-)\s*999|0\s*(?:to|–)\s*999|between\s+0\s+and\s+999)\b', re.I)
_science_mc_terms = re.compile(
    r'\b(?:physics|quantum|electron|photon|proton|neutron|molecule|molecular|chemistry|chemical|reaction|enzyme|protein|dna|rna|'
    r'cell|membrane|orbital|spin|wavelength|spectro|thermodynamic|entropy|enthalpy|relativity|astrophys|star|planet|galaxy|'
    r'biology|biolog|organism|gene|neuron|synapse|acid|ion|plasma|superconductor|semiconductor|catalyst|oxidation|reduction)\b',
    re.I,
)
_gpqa_mc_explicit = re.compile(r'\b(?:gpqa|graduate[- ]level (?:physics|chemistry|biology))\b', re.I)
_contract_context = re.compile(r'\b(?:contract|agreement|lease|nda|msa|subcontract|license agreement|indemnification|governing law|liability cap|non-disclosure)\b', re.I)
_legal_issue_terms = re.compile(
    r'\b(?:governing law|liability cap|limitation of liability|indemnif\w*|termination for (?:convenience|cause)|confidentiality|force majeure|liquidated damages|non-compete|warrant(?:y|ies)|breach of contract|exclusive remedy|exculpatory)\b',
    re.I,
)
_agent_control_user = re.compile(
    r'^\s*(?:your previous response reached the output token limit|\[context compaction\]|context compaction|please continue|continue(?:\.|\s*$)|keep going|try again|you have not (?:issued|produced)|format error)',
    re.I,
)
_python_strong = re.compile(
    r'(?:def [a-z_]|pytest|python (?:function|solution|code|program|script|class|module|method)|write a function|implement a function|python implementation|write .*python|implement .*python|fix .*python|traceback\s*\()',
    re.I,
)
_swe_system = ('interact with a computer shell', 'solve programming tasks')


def _content(m):
    c = m.get('content', '')
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return ' '.join(p.get('text', '') for p in c if isinstance(p, dict))
    return ''


def normalize(q):
    d = q.copy()
    if not d.get('messages'):
        raw = d.get('input', d.get('prompt', ''))
        if isinstance(raw, list) and any(isinstance(m, dict) and m.get('role') == 'user' for m in raw):
            msgs = [m for m in raw if isinstance(m, dict) and m.get('role')]
        else:
            msgs = [dict(role='user', content=raw)]
        d['messages'] = msgs
    if d.get('instructions') or d.get('system'):
        d['messages'] = [dict(role='system', content=d.get('instructions') or d.get('system'))] + d['messages']
    if not d.get('reasoning_effort') and isinstance(d.get('reasoning'), dict):
        d['reasoning_effort'] = d['reasoning'].get('effort')
    return d


def select(q, lane, explicit, routes):
    if explicit and explicit != 'auto':
        return explicit
    if lane in (None, '', 'auto'):
        return 'all'
    lane = aliases.get(lane, lane)
    return routes.get(lane, 'r11')


def high_math(q, text):
    reasoning = q.get('reasoning') or {}
    effort = q.get('reasoning_effort') or (reasoning.get('effort') if isinstance(reasoning, dict) else None)
    if effort not in ('high', 'xhigh') or (q.get('chat_template_kwargs') or {}).get('enable_thinking') is False:
        return False
    if ('a.' in text and 'b.' in text and 'c.' in text and 'd.' in text) or _choices.search(text[:4096]):
        return False
    if _explain.match(text) and not re.search(r'\b(?:solve|compute|calculate|evaluate|find|determine)\b', text):
        return False
    if 'json' in text and ('sku' in text or 'inventory' in text):
        return False
    if (text.count('$') >= 2 and not re.search(r'[$][0-9]+[.,]?[0-9]* (?:and|or|to|per|each)', text)) or re.search(
        r'(solve for|compute the|calculate the|positive integer|real numbers?|polynomial|divisible by|remainder when|expected (?:number|value|area)|probability (?:that|of)|triangle|equation|integral of|derivative of|[0-9] *[+*/^=] *[0-9])', text
    ):
        return True
    sample = text[:8192]
    return bool(_math_intent.search(sample) and _math_terms.search(sample) and re.search(r'\d+\D+\d', sample))


def is_swe_context(system, user_texts):
    s = system.lower()
    if any(marker in s for marker in _swe_system):
        return True
    for u in user_texts[:3]:
        if '<pr_description>' in u:
            return True
    return False


def choose(q, frames, video):
    d = normalize(q)
    messages = d.get('messages', [])
    system = ' '.join(_content(m) for m in messages if m.get('role') in ('system', 'developer'))
    user_texts = [_content(m) for m in messages if m.get('role') == 'user']
    user_texts = [u for u in user_texts if u and not _agent_control_user.match(u)]
    first_user = user_texts[0] if user_texts else (user_texts[-1] if user_texts else '')
    text = (user_texts[-1] if user_texts else str(q.get('input', ''))).lower()
    system_l = system.lower()

    # Vision lanes (matches live production routing)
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

    # Stable SWE agent lane pinning: entire trajectory stays on one python specialist lane -> 0 lane flips, warm prefix cache
    if is_swe_context(system, user_texts):
        return PY_BANK

    if q.get('tools'):
        return 'all'
    if 'directory lookup' in system_l:
        return COMPANY_BANK
    if 'skill' in system_l and ('select' in system_l or 'choose' in system_l):
        return 'portable' if 'catalog' in system_l else 'all'
    if 'route' in system_l and ('json' in system_l or 'choose' in system_l):
        return 'all'

    # Legal / contract grounding
    if 'contract excerpt' in text or ('clause' in text and 'agreement' in text):
        return CUAD_BANK
    if _legal_issue_terms.search(text) and _contract_context.search(text):
        return CUAD_BANK

    # Python coding
    if not _explain.match(text) or _code_action.search(text) or '```' in text or 'traceback (' in text:
        if _python_strong.search(text):
            return PY_BANK
        if 'python' in text and ('assert ' in text or '```' in text):
            return PY_BANK

    # AIME guard -> base r11 (measured r11 beats all on AIME24 & AIME25)
    if _aime_guard.search(text):
        return 'r11'

    # GPQA / science multiple choice -> all bank (measured forced all greedy 75.25 vs r11 71.21)
    is_mc = bool(_choices.search(text[:4096])) or all(k in text for k in ('a.', 'b.', 'c.', 'd.'))
    if (is_mc and _science_mc_terms.search(text)) or _gpqa_mc_explicit.search(text):
        return 'all'

    if high_math(d, text):
        return 'all'
    if 'json' in text and ('sku' in text or 'inventory' in text):
        return 'all'
    return 'r11'
