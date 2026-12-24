"""Create a metadata inventory linked to the exact indexed source snapshots."""
import json
from pathlib import Path

from bs4 import BeautifulSoup

from src.prediction.registry import file_hash


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / 'knowledge/sources'
INDEX = ROOT / 'knowledge/index'
RIGHTS = {
    'NIDDK': {
        'policy_url': 'https://www.niddk.nih.gov/copyright',
        'policy_scope': 'General site content can be reused with attribution, subject to third-party exceptions and logo restrictions.',
        'page_license': None,
        'distribution': 'metadata_only_pending_page_review',
    },
    'WHO': {
        'policy_url': 'https://www.who.int/about/policies/publishing/copyright',
        'policy_scope': 'Publication and reuse terms depend on the material and applicable license.',
        'page_license': None,
        'distribution': 'metadata_only_pending_page_review',
    },
    'CDC': {
        'policy_url': None,
        'policy_scope': 'No indexed snapshot to assess.',
        'page_license': None,
        'distribution': 'metadata_only_no_indexed_snapshot',
    },
}


def page_date(raw, document):
    soup = BeautifulSoup(raw, 'html.parser')
    reviewed = soup.select_one('.dk-review-date')
    if reviewed:
        return {'kind': 'publisher_reviewed_label', 'label': ' '.join(reviewed.stripped_strings)}
    if document['publisher'] == 'WHO':
        timestamp = soup.select_one('.date .timestamp')
        if timestamp:
            return {'kind': 'publisher_page_date', 'label': ' '.join(timestamp.stripped_strings)}
    if document.get('published'):
        return {'kind': 'extracted_publication_date', 'label': document['published']}
    return None


def main():
    declarations = json.loads((SOURCE_DIR / 'manifest.json').read_text(encoding='utf-8'))['sources']
    index_manifest = json.loads((INDEX / 'manifest.json').read_text(encoding='utf-8'))
    files = index_manifest['source_document_hashes']
    rows = []
    for declared in declarations:
        source_id = declared['source_id']
        filename = f'{source_id}.json'
        row = {**declared, 'rights': RIGHTS[declared['publisher']]}
        if filename not in files:
            rows.append({**row, 'indexed': False})
            continue
        document_path = SOURCE_DIR / 'documents' / filename
        raw_path = SOURCE_DIR / 'snapshots' / f'{source_id}.html'
        if file_hash(document_path) != files[filename]:
            raise ValueError(f'indexed source document changed: {source_id}')
        document = json.loads(document_path.read_text(encoding='utf-8'))
        if document['requested_url'] != declared['url'] or file_hash(raw_path) != document['snapshot_sha256']:
            raise ValueError(f'indexed snapshot provenance changed: {source_id}')
        rows.append({**row, 'indexed': True, 'url': document['url'], 'title': document['title'],
                     'retrieved_at': document['retrieved_at'], 'page_date': page_date(raw_path.read_bytes(), document),
                     'snapshot_sha256': document['snapshot_sha256'], 'document_sha256': files[filename],
                     'source_text_sha256': document['text_sha256']})
    indexed = [row for row in rows if row['indexed']]
    if set(row['source_id'] for row in indexed) != set(index_manifest['source_ids']):
        raise ValueError('source inventory does not cover the exact index corpus')
    result = {'index_manifest_sha256': file_hash(INDEX / 'manifest.json'),
              'contains_source_text': False, 'indexed_snapshots_verified': len(indexed),
              'indexed_sources_with_publisher_date': sum(row['page_date'] is not None for row in indexed),
              'local_corpus_distribution_status': 'page_license_review_required',
              'sources': rows}
    (SOURCE_DIR / 'inventory.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key != 'sources'}), flush=True)


if __name__ == '__main__':
    main()
