"""Campaign-local adjudication of guarded DEER answers. Infrastructure errors are retry-only."""
import re
from pathlib import Path

from .paper_grade import GRADER_VERSION
from .paper_store import digest, once, read


class PendingGrades(RuntimeError):
    """The generation is durable but the enclosing unit cannot be published yet."""


def _request(release, q, ans, result):
    return dict(release=release, grader_version=GRADER_VERSION,
                question_id=q['question_id'], dataset=q.get('dataset','math'),
                reference=q['reference'], termination=ans['termination'],
                visible_sha256=digest(ans['visible']), pred=result['pred'], gold=result['gold'])


def _decision(request, correct, reason):
    if type(correct) is not int or correct not in (0, 1) or not isinstance(reason, str) or not reason.strip():
        raise ValueError('A review requires --correct 0 or 1 and a nonempty --reason')
    return dict(review_id=digest(request), correct=correct, reason=reason.strip())


def adjudicate(root, release, q, ans, result):
    """Bind any manual decision to the exact question, reference, completion and software."""
    if result.get('grader_version', GRADER_VERSION) != GRADER_VERSION:
        raise ValueError('Unexpected paper grader version')
    if result.get('status') != 'review':
        return result
    if root is None or result.get('correct') is not None:
        raise ValueError('Guarded grade needs an unresolved campaign review')
    request = _request(release, q, ans, result)
    key = digest(request)
    folder = Path(root)/'reviews'/key
    once(folder/'request.json', request)
    path = folder/'decision.json'
    if not path.exists():
        return dict(result, review_id=key)
    decision = read(path)
    if decision != _decision(request, decision['correct'], decision['reason']):
        raise ValueError('Mismatched review decision')
    return dict(result, status='reviewed', **decision)


def verify_review(release, q, ans, grade):
    if grade.get('status') == 'reviewed' or 'review_id' in grade:
        expected = _decision(_request(release, q, ans, grade), grade['correct'], grade['reason'])
        if grade.get('status') != 'reviewed' or expected['review_id'] != grade.get('review_id'):
            raise ValueError('Stored grade differs from review request')


def reviews(root, release, key=None, correct=None, reason=None):
    base = Path(root)/'reviews'
    if key is None:
        if correct is not None or reason is not None:
            raise ValueError('Choose the exact --review-id to adjudicate')
        return dict(pending=[dict(review_id=p.parent.name, **read(p))
                             for p in sorted(base.glob('*/request.json'))
                             if not (p.parent/'decision.json').exists()])
    if not re.fullmatch('[0-9a-f]{64}', key):
        raise ValueError('Invalid review id')
    request = read(base/key/'request.json')
    if (key != digest(request) or request['release'] != release
            or request['grader_version'] != GRADER_VERSION):
        raise ValueError('Review belongs to another answer or release')
    decision = _decision(request, correct, reason)
    once(base/key/'decision.json', decision)
    return decision
