"""Verify the producing engine of each physical natural-collection carrier offline."""
import hashlib
import json
from pathlib import Path
import re

from treecore.tree_pilot import PAPER_DEN
from .paper_grade import GRADER_VERSION
from .paper_prefill_receipt import verify_receipt
from .paper_store import check_host, digest, file_hash, read
from .profiles import PAPER_MODELS


def check_manifest(manifest, campaign, release):
    if (not campaign or not release or manifest.get('campaign_id') != campaign
            or manifest.get('release_digest') != release):
        raise ValueError('Collection campaign or release mismatch')


def producers(data):
    values = {digest(c['producer']): c['producer'] for c in data['carriers'].values()}
    return [values[key] for key in sorted(values)]


def producer_digest(receipt):
    return digest([receipt[k] for k in ('version', 'question_id', 'attempt', 'archive_sha256', 'producers')])


class CollectionProof:
    """Cache immutable host and engine evidence for the duration of one verification."""
    def __init__(self, campaign_root, manifest, campaign, release):
        check_manifest(manifest, campaign, release)
        if manifest.get('utility_length_denominator') != PAPER_DEN:
            raise ValueError('Wrong paper tree utility denominator')
        if manifest.get('grader') != GRADER_VERSION:
            raise ValueError('Training archive needs the current DEER grader')
        self.root = Path(campaign_root)
        self.model = manifest['model_key']
        self.revision = manifest['revision']
        if (self.model not in PAPER_MODELS or self.revision != PAPER_MODELS[self.model]['revision']
                or manifest.get('schema') != 'etcrc-paper-v0.2-tree'
                or manifest.get('profile_id') != 'collect_ratio06_b16384' or manifest.get('budget') != 16384
                or 'think_ratio' not in manifest or manifest['think_ratio'] != .6
                or manifest.get('force_think_close') is not True):
            raise ValueError('Expected frozen model and budget-matched collection protocol')
        self.release = release
        self.ids = manifest['ids']
        self.version = digest(manifest)
        self.hosts = {}
        self.engines = {}

    def engine(self, producer):
        if not isinstance(producer, dict):
            raise ValueError('Missing natural carrier producer')
        host = producer.get('host_digest')
        uid = producer.get('engine_instance')
        checksum = producer.get('prefill_sha256')
        n = producer.get('concurrency')
        if (not isinstance(host, str) or not re.fullmatch('[0-9a-f]{64}', host)
                or not isinstance(uid, str) or not re.fullmatch('[0-9a-f]{32}', uid)
                or not isinstance(checksum, str) or not re.fullmatch('[0-9a-f]{64}', checksum)
                or type(n) != int or n < 1):
            raise ValueError('Invalid natural carrier producer')
        key = (host, uid)
        if key in self.engines:
            if self.engines[key] != (checksum, n):
                raise ValueError('Conflicting natural engine evidence')
            return
        if host not in self.hosts:
            self.hosts[host] = check_host(self.root, host, self.release, self.model)
        if self.hosts[host]['revision'] != self.revision:
            raise ValueError('Collection host model revision mismatch')
        path = self.root/'release/hosts'/host/'prefill'/(uid+'.json')
        if file_hash(path) != checksum:
            raise ValueError('Natural prefill checksum mismatch')
        record = read(path)
        if record.get('concurrency') != n or type(record.get('concurrency')) != int:
            raise ValueError('Natural prefill concurrency mismatch')
        verify_receipt(record, model=self.model, host=host, instance=uid, kind='natural',
                       concurrency=n, host_revision=self.revision)
        self.engines[key] = (checksum, n)

    def worker(self, record):
        if record.get('version') != self.version:
            raise ValueError('Collection worker manifest mismatch')
        self.engine(record.get('producer'))

    def carrier(self, carrier):
        if carrier.get('protocol_version') != self.version:
            raise ValueError('Carrier differs from original collection manifest')
        grade = carrier.get('grade', {})
        if (grade.get('grader_version') != GRADER_VERSION or grade.get('correct') not in (0, 1)
                or grade.get('status') not in ('graded', 'reviewed') or grade.get('question_id') != carrier.get('question_id')):
            raise ValueError('Unresolved or incompatible training grade')
        self.engine(carrier.get('producer'))

    def archive(self, data):
        if data.get('version') != self.version or not data.get('carriers'):
            raise ValueError('Physical archive differs from original collection manifest')
        for cid, carrier in data['carriers'].items():
            if carrier['carrier_id'] != cid:
                raise ValueError('Physical carrier identity mismatch')
            self.carrier(carrier)

    def compact(self, qid, receipt, expected):
        rows = receipt.get('producers')
        if (receipt.get('version') != self.version or receipt.get('question_id') != qid
                or not isinstance(rows, list) or not rows or producer_digest(receipt) != expected):
            raise ValueError('Changed collection producer receipt')
        for row in rows:
            self.engine(row)

    def dependencies(self):
        base = self.root/'release/hosts'
        for h in self.hosts:
            yield base/h/'environment.json'
        for h, uid in self.engines:
            yield base/h/'prefill'/(uid+'.json')

    def question(self, archive, index, qid, receipt):
        """Read the physical tree for fitting and verify its original carrier outcomes."""
        attempt = receipt['attempt']
        if (Path(attempt).name != attempt or not attempt.startswith('attempt-')
                or receipt['question_id'] != qid or receipt['version'] != self.version):
            raise ValueError('Changed collection question receipt')
        path = archive/f'{index:04d}'/attempt/'view.json'
        checksum = receipt['archive_sha256']
        body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != checksum:
            raise ValueError('Changed physical training archive')
        data = json.loads(body)
        del body
        self.archive(data)
        if producers(data) != receipt.get('producers'):
            raise ValueError('Physical carriers differ from question producer receipt')
        if [q['question_id'] for q in data['questions']] != [qid]:
            raise ValueError('Changed physical collection question')
        for cid, carrier in data['carriers'].items():
            rel = Path(carrier['directory'])
            if (len(rel.parts) != 4 or rel.parts[0] != f'{index:04d}' or not rel.parts[1].startswith('attempt-')
                    or rel.parts[2:] != ('carriers', cid)):
                raise ValueError('Physical carrier directory mismatch')
            folder = archive/rel
            record = read(folder/'receipt.json')
            outcome = (folder/'outcome.json').read_bytes()
            if hashlib.sha256(outcome).hexdigest() != record['sha256'] or json.loads(outcome) != carrier:
                raise ValueError('Physical carrier differs from archived outcome')
        return data


def collection_proof(cache, root, archive, campaign, release):
    if archive not in cache:
        cache[archive] = CollectionProof(root, read(archive/'manifest.json'), campaign, release)
    return cache[archive]
