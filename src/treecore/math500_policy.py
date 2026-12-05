from functools import lru_cache

import re

from .evaluation import last_boxed,numeric_answer

GRADER_VERSION='eos_think_lastbox_scalar_exact_or_mathverify090_strict_v1'

def canonical_text(text):
    """Only spacing/TeX presentation, never extract a number from an expression."""
    value=text.strip().strip('$').strip()
    value=re.sub(r'\\(?:left|right)\b','',value)
    value=re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}',r'\1',value)
    return re.sub(r'\s+','',value)

@lru_cache(maxsize=2048)
def parse_math(answer):
    from math_verify import parse,LatexExtractionConfig
    return parse('$'+answer+'$',extraction_config=[LatexExtractionConfig()],
                 fallback_mode='no_fallback',extraction_mode='first_match',parsing_timeout=5)

def answer_equivalent(predicted,gold):
    """Preserve the old exact scalar comparison whenever both operands support it."""
    try:
        a=numeric_answer(predicted);b=numeric_answer(gold)
        return a==b,'EXACT_SCALAR',True
    except (ValueError,ArithmeticError):
        pass
    if canonical_text(predicted)==canonical_text(gold):
        return True,'CANONICAL_EXACT',True
    from math_verify import verify
    expected=parse_math(gold);actual=parse_math(predicted)
    if not expected or not actual:return False,'MATH_VERIFY_UNPARSED',False
    return bool(verify(expected,actual,strict=True,float_rounding=6,
                       numeric_precision=15,timeout_seconds=5)),'MATH_VERIFY_STRICT',True

def grade_math500(text,reference,termination_reason,*,require_think_close=True):
    """EOS and Thinking-close gates unchanged; inspect only final complete box."""
    result={'correct':0,'parsed_answer':None,'gold_answer':reference,
            'valid_final_answer':False,'failure_reason':None,'grader_version':GRADER_VERSION,
            'equivalence_method':None}
    if termination_reason!='EOS':result['failure_reason']=termination_reason;return result
    if require_think_close and '</think>' not in text:
        result['failure_reason']='THINKING_NOT_CLOSED';return result
    final=text.rsplit('</think>',1)[-1];boxed=last_boxed(final)
    if boxed is None:result['failure_reason']='NO_COMPLETE_FINAL_BOX';return result
    correct,method,parsed=answer_equivalent(boxed,reference)
    result.update(correct=int(correct),parsed_answer=boxed,valid_final_answer=parsed,
                  equivalence_method=method,failure_reason=None if parsed else 'UNSUPPORTED_FINAL_ANSWER')
    return result
