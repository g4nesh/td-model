"""Three novels and three nonfiction works for the 60% elimination study.

python -m scripts.regret_text [--source-dir DIR | --verify-only]
The overlap check needs the full restored project and prints the source catalog.
"""
from __future__ import annotations

from importlib import util
import json
from pathlib import Path
import runpy

from scripts.transfer_data import SPLITS, _json_bytes, _read_file, sha256


DEFAULT_ROOT = Path("data/regret-text-20261229")
SOURCES = {
    "mansfield": dict(
        ebook=141,
        title='Mansfield Park',
        author='Jane Austen',
        credits='An Anonymous Volunteer and David Widger',
        language='English',
        revision='2026-01-30',
        bytes=929142,
        sha256='b34723544dbe8185e786d0fdd47e42e7e1ac4265b84141e31ca260c1e36b68d8',
        start=862,
        end=910241,
        body='cea1233735c0f031a1eb4441945e26fd272fe7c92c551158f9ad33b0d74570b1',
        license='d44ba41dcefe3ffe56cc2b2d663ca2b70eafe458dc326af69222e2ab5cc0bf3d',
        splits=['0d636e764a6130a099800f9e3d247e5af8735c86ed431bcb3c5523b0d863d974',
                '2d8a6b0e19f1bda174982766cd6e7dccc28faa9b8326bef6c66ea4ff349fdd2f',
                '01a5e16d2b8aeb56d8c7d1807587093fd8fcdc4a4397004b941a6beef40d75fd']),
    "leviathan": dict(
        ebook=3207,
        title='Leviathan',
        author='Thomas Hobbes',
        credits='Edward White and David Widger',
        language='English',
        revision='2025-09-17',
        bytes=1254939,
        sha256='3de1e492641d939567a8b0de827fb13e1ad992324f9ac8b204f60475009b7294',
        start=842,
        end=1236043,
        body='0f63dc6e68eea5f58d407de0735b4e2a6c0dba0622e411b38cb6b443e2454c03',
        license='303ac0c62b1fab5bcdaf4910a5141105fde873e55d968bf923ed797137a8de5c',
        splits=['ddd806214ced9f248afb45f1ec11b2220f010a8bd6db79085050f67a5ab3289c',
                '79bb2ef74e063a8c082cc99ce9dd92b173fc45c2e085f31f9e371bb78aef22b9',
                'dbb5d493714d6706ed9e6a27a2ae5dfa2aabe7075bf7a66373811d50d9a34df9']),
    "tono": dict(
        ebook=718,
        title='Tono-Bungay',
        author='H. G. Wells',
        credits='John Bean; Diane Bean and David Widger',
        language='English',
        revision='2026-04-17',
        bytes=804948,
        sha256='e1533c6e0d9e9aec7245190be8d095ab6655d07d75f55df70cea3acd7cb76634',
        start=852,
        end=786050,
        body='63eb2917fd6e23143f4ad809707b3fc65539730bf0754f95d9b19dc423b9dcae',
        license='075c41905205ebbd432aff78f42f313bb7ac3307389c6f6331b23469be49d808',
        splits=['c631310660fbb5b92e9df31ca252d60f85adb9597c8f0ee4c2e87de4c9d6e58a',
                'a89200a3f3f54ed8757105a7fa626d67721cdc9eb8ccb96feb3a885f30704667',
                '5d3e8a2a36dd426e9f0741c08aecd001362dfc1c32f0f78067b87d41e682bc5a']),
    "history": dict(
        ebook=7142,
        title='The History of the Peloponnesian War',
        author='Thucydides',
        credits='Translated by Richard Crawley. Albert Imrie and David Widger',
        language='English',
        revision='2026-04-03',
        bytes=1217310,
        sha256='b7df28eabde17b252e38e808c5d9c287ac69d9503e2958ba74bd316922963b14',
        start=951,
        end=1198387,
        body='8cfd63c67c374352e59d12e454fadea17a04c37097184744b1c46098ca470c38',
        license='324f5e2d434927064aed19b2cc957648fd52a5efef6a9af1c8274aeaf540a535',
        splits=['6f5698f713757b523f16f03fdbb8c57875d44c6700cceca89c51eb761eafb1b4',
                'c8a6e3dd66889f076d97c35f7392463aa301afe83abebc09f6b1e69202154b92',
                '86311dfb38ad4930b8ccd85dd73933f7f61cdbc6d55f16fc475f5a03b0ec69d7']),
    "island": dict(
        ebook=1268,
        title='The Mysterious Island',
        author='Jules Verne',
        credits='Translated by Agnes Kinloch Kingston. Anthony Matonak',
        language='English',
        revision='2024-10-29',
        bytes=1171510,
        sha256='7133452f63b49690043b6c9af5516bd30f76b39ac6526dacfdc322ae4600a689',
        start=900,
        end=1152602,
        body='156760c240801eb73daf53ffefc7be03879403d5e30a96bc3c83d5b85a407ff8',
        license='66a439ee56de839f0ea712aa1e31f30a3b2cb879bee982352eabc403931d2f57',
        splits=['00048545a312b982aa7247532fc301e978525d7bac515223c7cc904776fd186b',
                'f7f9d6eaf22c45dec2525f0ef8b70dd7a4e13e878be5b06a005909d13c4e3711',
                '6d57de0a883e9b74798e3eeb05a4aa470ba5e85c9be6ba9e5d0c2dbaa26af390']),
    "republic": dict(
        ebook=1497,
        title='The Republic',
        author='Plato',
        credits='Translated by Benjamin Jowett. Sue Asscher and David Widger',
        language='English',
        revision='2026-10-03',
        bytes=1244165,
        sha256='3d2e397122881d7737a48fb80e71cddf4c78cda54ceac7e0905fe945dfab48fd',
        start=874,
        end=1225266,
        body='bc33b8039664e9a993117987dfb3baa59f72d8fc1aea719148c4eb7d1d53ce6a',
        license='e932709c646a63552c10bdbeab2a8249ef6cecfdcce828eb98d4c389d3faa2b4',
        splits=['9c996078ff60e86aa2c00fe7df3993e4d59f78268d05b210ab9d6fd4adeb63bf',
                '1ffce8c6849236066f1b6c7c5ca6741b911471ab1bafa93baa251724c9b42c9f',
                'fa7d90930f3f15ddf36392ea139817f30512f78c2f972e0c8bcb076c068a9bf5']),
}
CORPORA = tuple(SOURCES)
TITLES = {name: s["title"] for name, s in SOURCES.items()}


# The frozen loader binds its catalog at module scope. Give it an isolated
# namespace so previous studies remain unchanged, even within one process.
_spec = util.find_spec("scripts.scale_text")
_loader = util.module_from_spec(_spec)
_spec.loader.exec_module(_loader)
_loader.DEFAULT_ROOT = DEFAULT_ROOT
_loader.SOURCES = SOURCES
_loader.CORPORA = CORPORA
_loader.TITLES = TITLES
TRAIN_BYTES = (60_000, 105_000, 180_000)
_loader.TRAIN_BYTES = TRAIN_BYTES
expected_manifest = _loader.expected_manifest

# Always pass root explicitly. The original functions' defaults were bound
# when the loader was defined.
def prepare_dataset(dataset, root=DEFAULT_ROOT, source_bytes=None):
    return _loader.prepare_dataset(dataset, root, source_bytes)


def prepare_all(root=DEFAULT_ROOT, source_dir=None, *, datasets=None):
    return _loader.prepare_all(root, source_dir, datasets=datasets)


def audit_dataset(dataset, root=DEFAULT_ROOT):
    return _loader.audit_dataset(dataset, root)


def load_data(dataset, root=DEFAULT_ROOT):
    return _loader.load_data(dataset, root)


def load_subset(row, root=DEFAULT_ROOT):
    return _loader.load_subset(row, root)


def load_test(dataset, root=DEFAULT_ROOT):
    return _loader.load_test(dataset, root)


def inspect_collection():
    """Fail closed on changed or overlapping splits, including held-out text."""
    prior = json.loads(Path("catalog/factor-text-20261229/sources.json").read_bytes())
    previous = prior["overlap_audit"]["previous_split_sha256"].copy()
    for item in prior["datasets"]:
        for key, spec in item["split_files"].items():
            path = Path(prior["root"])/item["dataset"]/(key+".txt")
            previous[str(path)] = spec["sha256"]
    if len(previous) != 123:
        raise ValueError("Expected 117 earlier splits and all six from the factorial search")
    datasets, current = [], {}
    for dataset in CORPORA:
        audit = audit_dataset(dataset)
        m = expected_manifest(dataset)
        split_files = {key: m["files"][key+".txt"] for key in SPLITS}
        for key, spec in split_files.items():
            path = DEFAULT_ROOT/dataset/(key+".txt")
            current[str(path)] = _read_file(path, spec)
        train = current[str(DEFAULT_ROOT/dataset/"train.txt")]
        datasets.append(dict(dataset=dataset, manifest_sha256=audit["manifest_sha256"],
                             source=m["source"], split_files=split_files,
                             prefix_sha256={str(n): sha256(train[:n]) for n in TRAIN_BYTES}))
    matches = runpy.run_path("catalog/exposure-text-20261228/audit.py")["matches"]
    for match in matches(current, previous):
        raise ValueError(f"Unexpected exact overlap of at least 128 bytes: {match}")
    collection = dict(
        provider=prior["collection"]["provider"], revisions=prior["collection"]["revisions"],
        format=prior["collection"]["format"],
        excluded_works=[
            dict(ebook=158, title='Emma',
                 sha256='532b122b4e6a76cc556d6fdcd729b5892f5c4ce4a1b7060b9f832adfad8680dc',
                 reason='Three spans in training matched an earlier training split (Middlemarch).'),
            dict(ebook=110, title="Tess of the d'Urbervilles: A Pure Woman",
                 sha256='503e08df0ca12fb21f4db9df75cfa97f9ba31b4d136add695b9e3e350b1699b1',
                 reason='A span in validation matched the proposed test split.'),
            dict(ebook=10615, title='An Essay Concerning Humane Understanding, Volume 1',
                 sha256='a12707722f72598adffbe3a211403ff9351b3c24db44d009c5debefb10cbc5e2',
                 reason='A span in training matched the proposed validation split.'),
            dict(ebook=82, title='Ivanhoe: A Romance',
                 sha256='188187a4af0956b01ccb0a9f8fb50587ffa4fca0b2d12d8ff5a82fc6f05f15e0',
                 reason='Four spans in training matched an earlier training split (Middlemarch).'),
            dict(ebook=621, title='The Varieties of Religious Experience: A Study in Human Nature',
                 sha256='bcfadbaeb796fdd8a721909409d27e42a81a9beed814b60d708a9f4559712bf2',
                 reason='Recurring text in training overlapped the proposed validation split.'),
            dict(ebook=3913, title='The Confessions of Jean Jacques Rousseau — Complete',
                 sha256='8201775fd01727165cc6b7d05e00b77583c8c423bf7610ec2b002b068a2270cb',
                 reason='Reserve only. Three other nonfiction works passed the audit.'),
        ],
        verification="python -m scripts.regret_text --verify-only")
    return dict(
        schema="td-regret-corpora-collection-v1", root=str(DEFAULT_ROOT),
        scope="Three novels and three nonfiction works in English, including translations. Each prefix shares "
              "validation and test bytes within a work. Sizes and seeds are repeated measures.",
        collection=collection, datasets=datasets,
        overlap_audit=dict(minimum_span_bytes=128, previous_split_sha256=previous, maximal_exact_matches=[],
                           scope="Every pair among the 18 new full splits plus each against 123 earlier "
                                 "full splits. Does not rule out shorter matches or paraphrases.",
                           verification="python -m scripts.regret_text --verify-overlap"))


_loader.inspect_collection = inspect_collection
_loader.__doc__ = __doc__
main = _loader.main

if __name__ == "__main__":
    main()
