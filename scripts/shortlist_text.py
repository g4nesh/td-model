"""Six novels and six nonfiction works for the shortlist pilot.

python -m scripts.shortlist_text [--source-dir DIR | --verify-only | --verify-overlap]
The overlap check needs the full restored project and prints the source catalog.
"""
from __future__ import annotations

from importlib import util
import json
from pathlib import Path
import runpy

from scripts.transfer_data import SPLITS, _json_bytes, _read_file, sha256


DEFAULT_ROOT = Path("data/shortlist-text-20261230")
SOURCES = {
    "jungle": dict(
        ebook=140,
        title='The Jungle',
        author='Upton Sinclair',
        credits='David Meltzer, Christy Phillips, Scott Coulter, Leroy Smith and David Widger',
        language='English',
        revision='2026-01-10',
        bytes=854298,
        sha256='1a28274fdea8c1438ebad3d7d07946b3d8a0779754427ba4a4da3b64882b7514',
        start=892,
        end=835401,
        body='b5e226d9e1f8190952f1f4bbd8dd0608fe23e0d3ce37bc278b5c6d45f4405f43',
        license='243dfb3808335a5c809beb49399c34eaae5171ce562f7ad0197a70e24a2e81e1',
        splits=['66b70f522efe3d9834c7149a28d3c08ce7a4139fa4db15b963f68a1d4df0c28c',
                'f3b401d30f072e873cfc9dd934c3d0d6ca07bab21eb28d9e7a6552fdcdac1e5c',
                'e12bc01de1cd1d0960c68f57780dad7d0573716c99088787238ef4f5a3b27ec6']),
    "rousseau": dict(
        ebook=3913,
        title='The Confessions of Jean Jacques Rousseau — Complete',
        author='Jean-Jacques Rousseau',
        credits='Produced by David Widger',
        language='English',
        revision='2017-11-13',
        bytes=1585956,
        sha256='8201775fd01727165cc6b7d05e00b77583c8c423bf7610ec2b002b068a2270cb',
        start=980,
        end=1567016,
        body='8520745b8e9f6a1c93a6b66d1dd1e2607fedf280cddc360462f771250d45ea10',
        license='62ae65e2fd5a5f760946f68e0680fc3fd7353abc10b39050b0aa0b3b68c495ca',
        splits=['07f18b9c964003d6cccdae8fe360fe95cb1fe00c61dcefc0c62ae78ead43e306',
                'cc0be1c7c47d04bc7e324d7c2c4c4bd8c4252dea13b058acba38b4c1ff9de17b',
                'd2544c04971606362fa4a97d68b0f8eaf2df3c705f2f7b3c9fd5ad76efbd02c4']),
    "tomjones": dict(
        ebook=6593,
        title='History of Tom Jones, a Foundling',
        author='Henry Fielding',
        credits='Text file produced by Carlo Traverso, Charles Franks, and the Online Distributed Proofreading Team. This file has been cross-checked with two other different editions available on-line HTML file produced by David Widger',
        language='English',
        revision='2025-12-23',
        bytes=2033862,
        sha256='7cfe88bd437e85a46407d85a5ccc4e62db030878270eedaaa0580cd91d3da9e1',
        start=1147,
        end=2014942,
        body='924a8111416da3ef58c497a256b74ed056abbe0140676b0502dd7d36e5eef322',
        license='6195c7b26ae705e69dc571b1e6e081dff7c672cd606e0b1526c1055dedddbb17',
        splits=['97ed2f6796c609c5d66ca99f1bbba8f034f54894c07cdf282c3a8f526e464d34',
                '0bf87a44e6839684a6d0de87879e66f82fd0d6f5cf0a836db263e754c4038337',
                'ad3a9c4b2901435ec2406b6cef45e13b2bdb00aeb5bd8c7bd25ea0ab293327ee']),
    "warfare": dict(
        ebook=505,
        title='History of the Warfare of Science with Theology in Christendom',
        author='Andrew Dickson White',
        credits='Produced by An Anonymous Volunteer, and David Widger',
        language='English',
        revision='2009-11-27',
        bytes=2010388,
        sha256='45d1eecdcb07b98df79c51af68394e5bd1e882b382b5943b138d853ade72f7e9',
        start=1030,
        end=1991439,
        body='eddfab61476ef94da425f302af5dd38ef4dcd35d17091819a8596231dbaa7682',
        license='a65f76025f6633c4dfb729759b2886aa2dccb71ffb8d38c182aa8fc428ee65cf',
        splits=['66ecd6142a47348e57848aa0fe22b8b72d318d68f73670cc805e203ddd7117b5',
                '7e224bbdb1b2f7e12d365465e9fe2071b9f24ca3caf7744f37cdc69bceab1757',
                'b2db5c014cbb780136431c3a1d075bf096a2939f8b95f1121b3f3cb0c3682529']),
    "carrie": dict(
        ebook=233,
        title='Sister Carrie: A Novel',
        author='Theodore Dreiser',
        credits='John Hamm and David Widger',
        language='English',
        revision='2024-10-09',
        bytes=942063,
        sha256='091801ae1f03d45e9f3bff3daff1fde3d44318fe3ced10c481f9822274a88e68',
        start=878,
        end=923154,
        body='a8d63c3d751d72505e570cb3c46bdefe3f5275515507387b9427b63aaa7cb861',
        license='c132353991da2380d6f935f67dbb337ef7e2429bfebf7c4da6b2e16417b203e7',
        splits=['ae873cd3c3563fda9b58048109bc63f6e0fdb13f09961c3a6d92e08cc8d6dd1c',
                'cc27173ab9ec4c07550bb4add6866f69436358e47333655e865e54c96ba7e566',
                'c9d3df2c887355a6d0cfeb959be8c159e9ee68a28c26b3086d1fd9a9cdfd7b81']),
    "hume": dict(
        ebook=4705,
        title='A Treatise of Human Nature',
        author='David Hume',
        credits='Col Choat and David Widger',
        language='English',
        revision='2025-06-10',
        bytes=1365602,
        sha256='9ff6a457b5b72d6e32e6159c2a6b2bf830efa914b213630fac2bbaaaf045b979',
        start=887,
        end=1346689,
        body='64b9ea47ebe83b7cbf43bd3458f8d3f1bea7f93f4d38547e53c5c9fe8d06e643',
        license='cb748a66cd0333eb80da9fa0301aee52eeb151272913003b74dfe5d7e82d6426',
        splits=['b0b6d3b2b683e2a45d809d954c3a0e1a131102256ff7573d1f1ed808ed6dee63',
                '2cbac7c27e520b0e0732e6a760ddd148bcf65471a509c073d35eb138a09bd5be',
                'eec377eb4cc35275373cb8464f6e592db47fc72d1ffa2bfdecfbb89c50769a54']),
    "ambassadors": dict(
        ebook=432,
        title='The Ambassadors',
        author='Henry James',
        credits='Richard D. Hathaway and Julia P DeRanek',
        language='English',
        revision='2022-09-17',
        bytes=971876,
        sha256='81ce00be93fab67f60ab020fb32550e929dcaa66702384c8f1e28bd3d882ac23',
        start=871,
        end=952974,
        body='b01f237f0fa00ff34959ffa2c9f9b9320b459c16f0d56b6e95c3740401f35ef0',
        license='8d4cf555ce97c3ae5acce50b2ef6eb37d5d02de0022fdd8387cd29ce067f8d7a',
        splits=['908de4f9d5a03a9176150bda838794d7b79ecc7a6c8be34d26b2aa9e22b170d6',
                '2a5e4c2e57a9cee36beeb8d85e290b8cbdeed121b424fe2c7ee7fbf2989789f0',
                'ca4fb5e834d670728bbf9d9f7e342ec13a560e308a2b2ddba0cb6319bad3ea6d']),
    "travels": dict(
        ebook=5891,
        title='Travels in West Africa: Congo Français, Corisco and Cameroons',
        author='Mary Henrietta Kingsley',
        credits='Les Bowler',
        language='English',
        revision='2024-10-28',
        bytes=1097558,
        sha256='b53c82f56788e740f8ecc1dd17d7c9c821863dbf3295d7acb1135e8ad0556a0b',
        start=991,
        end=1078609,
        body='d21b59e0f841d9b3c37d4121f082cb79299ad5ec433ee5d244c32d9a8a032909',
        license='a6c489a50b885e6fdadc70c553f7eab9d772e937e18218b9355394f72fbca405',
        splits=['037d0f85f57fb28239ab0a7eb48029e7b90250a06dad09f73db1478587eeb1f3',
                '72f9ad744a85e8d02fcd5cd8bfc84560b5915c0eae55894e99cff52d0406d912',
                '809317581c89d39ba3714a46a4b33e9503130975d712a2caddc6c939696a0b2b']),
    "native": dict(
        ebook=122,
        title='The Return of the Native',
        author='Thomas Hardy',
        credits='John Hamm and David Widger',
        language='English',
        revision='2024-10-29',
        bytes=838950,
        sha256='bdd2c262086b9c8ae4361ef1e7f29fcc9e462bbab108cbe94c3e972276444b14',
        start=881,
        end=820039,
        body='f9d4d8b1a015c48bc050802f1b956e5a4c56ec942a77968529159097c0680b0e',
        license='24237b77cee3431a474345eadaab7b468484fee6e9603e313d0f9fbf40e9220c',
        splits=['b4e6d15867ed057243a60a67d8d25001a8c8f4dbd6ebe7e84ce13b0caee07e63',
                '18ae73666189e46ad1ee46a046d021fa16c7bcb2d13d7848eaf6d004366e8c8d',
                'f998cc88245b8c60e14564afaf0d744721c6706bad91b468ff7fe52515e50100']),
    "marsh": dict(
        ebook=37957,
        title='Man and Nature; Or, Physical Geography as Modified by Human Action',
        author='George P. Marsh',
        credits='Produced by Julia Miller and the Online Distributed Proofreading Team at http://www.pgdp.net (This file was produced from images generously made available by The Internet Archive/American Libraries.)',
        language='English',
        revision='2011-11-09',
        bytes=1447714,
        sha256='23b74ede8624e448b994f2d2528ec96c3db18d41a511ad9efab756b119ca7af9',
        start=1160,
        end=1428761,
        body='e161aa2c50df3d1950587fdd6c5d76858c97f473364658b3f4099f4135ecece0',
        license='5b9088359d9c979eab218630005f2a8508aa4c5c56907df4dbe88ad414247078',
        splits=['c6348ecab18e0785e21d405d101635fbb99a61654882462593b68c90e2ae63a0',
                '0102212b430b33751fc58da2d81e5b2a1f9a8b4a5fd77e1dffaf92374c290528',
                '2f867b764fe9c6e2344b5c316cd14fe4dccc32c568efa2f1a5601c3e990dbcf7']),
    "trollope": dict(
        ebook=5231,
        title='The Way We Live Now',
        author='Anthony Trollope',
        credits='E-text prepared by Andrew Turek and revised by Joseph E. Loewenstein, M.D.',
        language='English',
        revision='2013-07-18',
        bytes=1966413,
        sha256='c20a030e53fe819abe469ad215ca63ea7afdd6348873b0417ef87b4ad2ce9443',
        start=917,
        end=1947507,
        body='459dc98bfc22b47c0c01b8e8ce31487a031767c7b3dc008cea7eef60d3e4e708',
        license='5abb5cbb8a05e14d5125209f712c20c3b2493cc0df75a7ec96120141bc901a79',
        splits=['3673d8ec455f7bb6199189231dc363bcbe79da802b2f653d8fa030661a9a645f',
                '522ab207f3ea135dd584c65287f7f5a2754b8e504bd6008f813073e31e4e494e',
                'dbcbd5855144349dbb84148d904558b77712af36ff05496278e2da942d52bc98']),
    "england": dict(
        ebook=1468,
        title='The History of England, from the Accession of James II — Volume 1',
        author='Baron Thomas Babington Macaulay Macaulay',
        credits='Produced by Ken West and David Widger',
        language='English',
        revision='2025-08-12',
        bytes=1382181,
        sha256='c15fcd950c6dade449b7a45236c7fd7cf53a22013555240147ff62dac08e4673',
        start=1050,
        end=1363227,
        body='cecdd117ec94afc57d79cddcb01644fb5aa6f88c8ea4d694d1e20f43e25781ba',
        license='bf53672202475a146231fdd3128a1bbe21dc1add816d838d307ab2059ef7c65b',
        splits=['f2b656ed9034cee4a3c360b9855d7f5096c5ec9c1a14a587483116b2f7b3d46b',
                '6fdde142d3513445974df9160028c9d7ec227f6855a148dd692d4ecb95484cc1',
                '7f14042f2b5f5a7096987baeff75663885c9b4785121ecf0fe6e4e17e713e2c9']),
}
CORPORA = tuple(SOURCES)
TITLES = {name: s["title"] for name, s in SOURCES.items()}
FICTION = ("jungle", "tomjones", "carrie", "ambassadors", "native", "trollope")
NONFICTION = ("rousseau", "warfare", "hume", "travels", "marsh", "england")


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
    prior = json.loads(Path("catalog/regret-text-20261229/sources.json").read_bytes())
    previous = prior["overlap_audit"]["previous_split_sha256"].copy()
    for item in prior["datasets"]:
        for key, spec in item["split_files"].items():
            path = Path(prior["root"])/item["dataset"]/(key+".txt")
            previous[str(path)] = spec["sha256"]
    if len(previous) != 141:
        raise ValueError("Expected 123 earlier splits and 18 from the elimination search")
    datasets, current = [], {}
    for dataset in CORPORA:
        audit = audit_dataset(dataset)
        m = expected_manifest(dataset)
        split_files = {key: m["files"][key+".txt"] for key in SPLITS}
        for key, spec in split_files.items():
            path = DEFAULT_ROOT/dataset/(key+".txt")
            current[str(path)] = _read_file(path, spec)
        train = current[str(DEFAULT_ROOT/dataset/"train.txt")]
        datasets.append(dict(dataset=dataset, genre="fiction" if dataset in FICTION else "nonfiction",
                             manifest_sha256=audit["manifest_sha256"],
                             source=m["source"], split_files=split_files,
                             prefix_sha256={str(n): sha256(train[:n]) for n in TRAIN_BYTES}))
    matches = runpy.run_path("catalog/exposure-text-20261228/audit.py")["matches"]
    for match in matches(current, previous):
        raise ValueError(f"Unexpected exact overlap of at least 128 bytes: {match}")
    collection = dict(
        provider=prior["collection"]["provider"],
        revisions="Last update date in the header, or release date if none. SHA256 pins original bytes.",
        format=prior["collection"]["format"],
        excluded_works=[
            dict(ebook=1355, title='The Underground City; Or, The Black Indies',
                 sha256='be66f76f47ace54b8f911425636fa62c5494c0473d2ee30f4731f0203425cae5',
                 reason='The body was shorter than the 750,000-byte minimum.'),
            dict(ebook=768, title='Wuthering Heights',
                 sha256='e533fe750589f0421d5d744576315f5c2b9b0d69e981179ea0551bbf134c5e02',
                 reason='The body was shorter than the 750,000-byte minimum.'),
            dict(ebook=2145, title='Ben-Hur: A tale of the Christ',
                 sha256='763c441de7fd00c97be268ca1ac670e6b046a3adcbd605779100f02b0d1dfaee',
                 reason='182 bytes from training matched the earlier Iliad validation split.'),
            dict(ebook=940, title='The Last of the Mohicans; A narrative of 1757',
                 sha256='0edf30ebe6709f554bc67af937025535ad11fcea9849e919d835da1ec70d1714',
                 reason='Three training spans matched Middlemarch training. A test span matched Iliad training.'),
            dict(ebook=26495, title='A System of Logic, Ratiocinative and Inductive (Vol. 1 of 2)',
                 sha256='68ca284bfbf0e7b6d4d6b1e1d301c3709a6fe4b3f38b22284c1146006bf7bd17',
                 reason='Reserve only. Six other nonfiction works passed the audit.'),
            dict(ebook=2707, title='The History of Herodotus — Volume 1',
                 sha256='b4a845d38e9051690201561803d2aa83f6589a7b3f80273b97d79801981e64a3',
                 reason='Reserve only. Six other nonfiction works passed the audit.'),
        ],
        verification="python -m scripts.shortlist_text --verify-only")
    return dict(
        schema="td-shortlist-corpora-collection-v1", root=str(DEFAULT_ROOT),
        scope="Six novels and six nonfiction works in English from Project Gutenberg. Each prefix shares "
              "validation and test bytes within a work. Sizes and seeds are repeated measures.",
        collection=collection, datasets=datasets,
        overlap_audit=dict(minimum_span_bytes=128, previous_split_sha256=previous, maximal_exact_matches=[],
                           scope="Every pair among the 36 new full splits plus each against 141 earlier "
                                 "full splits. Does not rule out shorter matches or paraphrases.",
                           verification="python -m scripts.shortlist_text --verify-overlap"))


_loader.inspect_collection = inspect_collection
_loader.__doc__ = __doc__
main = _loader.main

if __name__ == "__main__":
    main()
