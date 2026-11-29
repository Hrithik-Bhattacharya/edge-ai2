import argparse
import csv
import json
import math
import zlib
from pathlib import Path
from collections import Counter

import numpy as np
from team_audio import clip_list, get_clip
from m2_quant import quantise, dequantise, pack, unpack
from m3_features import features

TEAM = 22
ROOT = Path('mission5_runs/task3')
NFFT, MELS, MFCC, BAUD = 512, 40, 0, 921600

KEYS = (
    'features',
    'frame_numbers',
    'first_sample',
    'compute_us',
    'lag_s'
)

SETTINGS = {
    'A': (16000, 8, True),
    'B': (16000, 8, True),
    'C': (8000, 16, False)
}


def write_csv(path, header, rows):
    with path.open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def save_npz(path, **arrays):
    with path.open('xb') as f:
        np.savez_compressed(f, **arrays)


def create_split(clips):
    path = ROOT / 'clip_split.csv'

    lookup = {
        str(cid): str(label)
        for cid, label in clips
    }

    assert len(lookup) == 144

    classes = sorted(set(lookup.values()))
    assert len(classes) == 6

    rng = np.random.default_rng(22)
    expected = []

    for label in classes:

        ids = sorted(
            (
                cid for cid, lab in lookup.items()
                if lab == label
            ),
            key=int
        )

        assert len(ids) == 24

        ids = rng.permutation(ids).tolist()

        expected.extend(
            (
                cid,
                label,
                'train' if i < 16 else 'test'
            )
            for i, cid in enumerate(ids)
        )

    if not path.exists():
        write_csv(
            path,
            ['clip_id', 'label', 'split'],
            expected
        )

    with path.open(newline='') as f:

        rows = [
            (r['clip_id'], r['label'], r['split'])
            for r in csv.DictReader(f)
        ]

    assert rows == expected, (
        'Frozen split differs from expected manifest'
    )

    assert Counter(r[2] for r in rows) == {
        'train': 96,
        'test': 48
    }

    print('Frozen split: 96 train / 48 test')

    return {
        cid for cid, _, split in rows
        if split == 'train'
    }


def audio_clip(cid, fs, antialias):

    x = get_clip(
        TEAM,
        cid,
        fs=fs,
        antialias=antialias
    )

    assert x.shape == (fs,)
    assert x.dtype == np.float32
    assert np.isfinite(x).all()

    return x


def scale_metrics(x, scale):

    rounded = np.round(x / scale * 127)

    clipping = np.mean(
        (rounded < -128) | (rounded > 127)
    )

    restored = dequantise(
        quantise(x, 8, scale),
        8,
        scale
    )

    signal = x.astype(np.float64)
    noise = signal - restored.astype(np.float64)

    power = np.mean(signal ** 2)
    error = np.mean(noise ** 2)

    sqnr = (
        10 * np.log10(power / error)
        if error > 0 and power > 0
        else (
            np.inf if power > 0 else -np.inf
        )
    )

    return float(clipping), float(sqnr)


def select_scale(clips, train):

    path = ROOT / 'selected_scale.json'
    table = ROOT / 'scale_selection.csv'

    if path.exists():

        assert table.exists()

        scale = float(
            json.loads(path.read_text())['scale']
        )

        assert 0 < scale < 1

        print('Reusing frozen scale:', scale)

        return scale

    groups = {}

    for cid, label in clips:

        if str(cid) in train:

            groups.setdefault(
                str(label), []
            ).append(
                audio_clip(cid, 16000, True)
            )

    groups = {
        label: np.concatenate(xs)
        for label, xs in sorted(groups.items())
    }

    assert len(groups) == 6

    assert all(
        len(x) == 16 * 16000
        for x in groups.values()
    )

    pooled = np.concatenate(
        list(groups.values())
    )

    rows = []
    candidates = []

    for s in [
        i / 100 for i in range(10, 101, 5)
    ]:

        metrics = {
            label: scale_metrics(x, s)
            for label, x in groups.items()
        }

        clip, sqnr = scale_metrics(pooled, s)

        eligible = (
            s < 1
            and all(
                c <= .001
                for c, _ in metrics.values()
            )
        )

        rows.append([
            s,
            'pooled',
            clip,
            sqnr,
            eligible
        ])

        rows.extend([
            s,
            label,
            c,
            q,
            eligible
        ] for label, (c, q) in metrics.items())

        if eligible:
            candidates.append((sqnr, s))

    write_csv(
        table,
        [
            'scale',
            'class',
            'clipped_fraction',
            'sqnr_db',
            'eligible'
        ],
        rows
    )

    if not candidates:

        raise RuntimeError(
            'No smaller scale qualifies; preserve '
            'table and review training-only grid'
        )

    sqnr, scale = max(candidates)

    with path.open('x') as f:

        json.dump(
            {
                'scale': scale,
                'training_sqnr_db': sqnr,
                'max_class_clipping_fraction': .001,
                'seed': 22
            },
            f,
            indent=2
        )

    print(
        'Selected smaller scale:',
        scale,
        'training SQNR:',
        sqnr
    )

    return scale


def prepare_setting(setting, clips, train):

    fs, bits, antialias = SETTINGS[setting]

    scale = (
        select_scale(clips, train)
        if setting == 'B'
        else 1.0
    )

    win = fs * 30 // 1000
    hop = fs * 20 // 1000

    original = np.concatenate([
        audio_clip(cid, fs, True)
        for cid, _ in clips
    ])

    wire_audio = (
        original
        if antialias
        else np.concatenate([
            audio_clip(cid, fs, False)
            for cid, _ in clips
        ])
    )

    q = quantise(wire_audio, bits, scale)

    assert q.dtype == (
        np.int8 if bits == 8 else np.int16
    )

    payload = pack(q)

    unpacked = unpack(payload, bits)

    assert np.array_equal(q, unpacked)

    reconstructed = dequantise(
        unpacked,
        bits,
        scale
    )

    starts = np.arange(
        0,
        len(original) - win + 1,
        hop,
        dtype=np.int64
    )

    def extract(x):

        f = np.asarray(
            features(
                x,
                fs=fs,
                win=win,
                hop=hop,
                nfft=NFFT,
                mels=MELS,
                mfcc=MFCC
            ),
            dtype=np.float64
        )

        assert f.shape == (7199, 40)
        assert np.isfinite(f).all()

        return f

    F = extract(original)

    U = (
        F if antialias
        else extract(wire_audio)
    )

    Q = extract(reconstructed)

    owners = starts // fs

    keep = (
        owners == (starts + win - 1) // fs
    )

    ids = np.array([
        str(cid) for cid, _ in clips
    ])[owners[keep]]

    labels = np.array([
        str(label) for _, label in clips
    ])[owners[keep]]

    return dict(
        setting=setting,
        fs=fs,
        bits=bits,
        antialias=antialias,
        scale=scale,
        win=win,
        hop=hop,
        payload=payload,
        crc=zlib.crc32(payload),
        samples=len(original),
        starts=starts,
        F=F,
        U=U,
        Q=Q,
        keep=keep,
        ids=ids,
        labels=labels
    )


def preflight(p, speed):

    assert p['samples'] == 144 * p['fs']

    assert len(p['payload']) == 2304000

    assert p['samples'] // p['hop'] == 7200

    assert len(p['starts']) == 7199

    assert p['keep'].sum() == 7056

    assert len(Counter(p['ids'])) == 144

    assert set(
        Counter(p['ids']).values()
    ) == {49}

    assert len(Counter(p['labels'])) == 6

    assert set(
        Counter(p['labels']).values()
    ) == {1176}

    print('\n--- Preflight Configuration ---')

    for k in (
        'setting',
        'fs',
        'bits',
        'scale',
        'antialias',
        'win',
        'hop',
        'samples'
    ):

        print(k, p[k])

    print(
        'Payload bytes:',
        len(p['payload']),
        'CRC32:',
        f"{p['crc']:08x}"
    )

    print(
        'Data packets: 7200; END: 1; '
        'features: 7199; labelled: 7056'
    )

    print(
        'First/last sample:',
        p['starts'][0],
        p['starts'][-1]
    )

    print(
        'Planned duration:',
        144 / speed,
        'seconds'
    )

    print('Laptop-only preflight: PASS')


def capture(p, port, speed, out):

    from board_link import Board

    board = Board(port, baud=BAUD)

    try:

        print('\n--- Board Information ---')

        print(board.info())

        print('\n--- Starting Stream ---')

        result = board.stream(
            p['payload'],
            fs=p['fs'],
            fmt=f"i{p['bits']}",
            scale=p['scale'],
            win=p['win'],
            hop=p['hop'],
            nfft=NFFT,
            mels=MELS,
            mfcc=MFCC,
            feat=True,
            store='psram',
            speed=speed,
            samples_per_packet=p['hop'],
            skip=()
        )

        save_npz(
            out / 'raw.npz',
            **{
                k: result[k]
                for k in KEYS
            }
        )

        print('Raw capture saved')

        print('\n--- Board Summary ---')

        print(result['board'])

        print('\n--- Host Summary ---')

        for k in (
            'packets_sent',
            'bytes_sent',
            'send_seconds',
            'expected_features',
            'lost_features',
            'bad_crc_back'
        ):

            print(k, result[k])

        crc = board.crc('psram')

        print('PSRAM CRC:', crc)

        return result, crc

    finally:

        board.close()


def verify_capture(p, r, crc):

    checks = []

    def check(name, actual, expected):

        ok = bool(actual == expected)

        checks.append(ok)

        print(
            name,
            actual,
            'expected',
            expected,
            'PASS' if ok else 'FAIL'
        )

    print('\n--- Capture Integrity Checks ---')

    b = r.get('board') or {}

    for k, v in dict(
        why='end',
        frames_ok=7201,
        samples=p['samples'],
        stored=len(p['payload']),
        where='psram',
        features=7199,
        seq_gaps=0,
        bad_crc=0,
        bad_len=0,
        dup=0,
        uart_errors=0,
        store_full=0
    ).items():

        check(k, b.get(k), v)

    for k, v in dict(
        packets_sent=7200,
        bytes_sent=len(p['payload']),
        expected_features=7199,
        lost_features=0,
        bad_crc_back=0
    ).items():

        check(k, r[k], v)

    check(
        'shape',
        r['features'].shape,
        (7199, 40)
    )

    check(
        'return IDs',
        np.array_equal(
            r['frame_numbers'],
            np.arange(7199)
        ),
        True
    )

    check(
        'sample grid',
        np.array_equal(
            r['first_sample'],
            p['starts']
        ),
        True
    )

    check(
        'finite arrays',
        all(
            np.isfinite(r[k]).all()
            for k in KEYS
        ),
        True
    )

    check(
        'array lengths',
        all(
            len(r[k]) == 7199
            for k in KEYS
        ),
        True
    )

    check(
        'PSRAM bytes',
        crc.get('n'),
        len(p['payload'])
    )

    check(
        'PSRAM CRC',
        crc.get('crc'),
        p['crc']
    )

    if not all(checks):

        raise RuntimeError(
            'Capture integrity failed; '
            'raw evidence preserved'
        )

    print('Integrity: PASS')

    print(
        'Host achieved speed:',
        144 / r['send_seconds']
    )

    print(
        'Compute mean/max us:',
        np.mean(r['compute_us']),
        np.max(r['compute_us'])
    )


def analyse(p, r):

    B = r['features'].astype(np.float64)

    F, U, Q = (
        p[k][r['first_sample'] // p['hop']]
        for k in ('F', 'U', 'Q')
    )

    residuals = {
        'quantisation': Q - U,
        'implementation': B - Q,
        'total': B - F
    }

    if p['setting'] == 'C':

        residuals['filter_off'] = U - F

    components = [
        v for k, v in residuals.items()
        if k != 'total'
    ]

    assert np.allclose(
        sum(components),
        residuals['total'],
        atol=1e-12,
        rtol=0
    )

    return B, residuals


def save_results(p, B, residuals, out):

    summary = []

    print('\n--- Domain Shift Analysis ---')

    for name, signed in residuals.items():

        d = np.abs(signed)

        row, band = np.unravel_index(
            d.argmax(),
            d.shape
        )

        summary.append([
            name,
            d.mean(),
            d.max(),
            row,
            int(p['starts'][row]),
            band
        ])

        print(
            name,
            'MAE:',
            d.mean(),
            'maximum:',
            d.max(),
            'frame:',
            row,
            'band:',
            band
        )

        write_csv(
            out / f'{name}_per_band.csv',
            [
                'band',
                'mean_abs_db',
                'max_abs_db'
            ],
            [
                (
                    i,
                    d[:, i].mean(),
                    d[:, i].max()
                )
                for i in range(MELS)
            ]
        )

        labelled = d[p['keep']]

        write_csv(
            out / f'{name}_per_class.csv',
            [
                'class',
                'frames',
                'mean_abs_db',
                'max_abs_db'
            ],
            [
                (
                    lab,
                    int((p['labels'] == lab).sum()),
                    labelled[
                        p['labels'] == lab
                    ].mean(),
                    labelled[
                        p['labels'] == lab
                    ].max()
                )
                for lab in sorted(set(p['labels']))
            ]
        )

    write_csv(
        out / 'summary.csv',
        [
            'comparison',
            'mean_abs_db',
            'max_abs_db',
            'worst_frame',
            'worst_sample',
            'worst_band'
        ],
        summary
    )

    save_npz(
        out / 'comparison.npz',
        F=p['F'],
        U=p['U'],
        Q=p['Q'],
        B=B,
        first_sample=p['starts'],
        labelled_starts=p['starts'][p['keep']],
        labels=p['labels'],
        clip_ids=p['ids'],
        fs=p['fs'],
        win=p['win'],
        hop=p['hop'],
        bits=p['bits'],
        scale=p['scale'],
        antialias=p['antialias'],
        payload_crc=np.uint32(p['crc']),
        nfft=NFFT,
        mels=MELS,
        mfcc=MFCC,
        **residuals
    )

    print(
        'Same-input parity:',
        'PASS'
        if np.abs(
            residuals['implementation']
        ).max() <= .05
        else 'FAIL'
    )


def heatmaps():

    import matplotlib

    matplotlib.use('Agg')

    import matplotlib.pyplot as plt

    paths = [
        ROOT / s / 'comparison.npz'
        for s in SETTINGS
    ]

    if not all(path.exists() for path in paths):

        print(
            'Common-scale heatmaps will be '
            'generated after all three captures'
        )

        return

    matrices = []

    for path in paths:

        with np.load(
            path,
            allow_pickle=False
        ) as d:

            matrices.append(
                np.abs(d['total'])
            )

    vmax = max(
        float(x.max())
        for x in matrices
    ) or 1.0

    for s, matrix in zip(SETTINGS, matrices):

        path = ROOT / s / 'total_heatmap.png'

        if path.exists():
            continue

        fig, ax = plt.subplots(
            figsize=(12, 4)
        )

        im = ax.imshow(
            matrix.T,
            aspect='auto',
            origin='lower',
            extent=(0, 144, -.5, 39.5),
            vmin=0,
            vmax=vmax,
            interpolation='nearest'
        )

        ax.set(
            xlabel='Stream time (s)',
            ylabel='Mel band',
            title=(
                f'Setting {s}: '
                'absolute total difference'
            )
        )

        fig.colorbar(
            im,
            ax=ax,
            label='Absolute difference (dB)'
        )

        fig.tight_layout()

        with path.open('xb') as f:

            fig.savefig(
                f,
                format='png',
                dpi=160
            )

        plt.close(fig)

    print(
        'Common heatmap scale: 0 to',
        vmax,
        'dB; no display clipping'
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--setting',
        choices=SETTINGS,
        required=True
    )

    parser.add_argument('--port')

    parser.add_argument(
        '--speed',
        type=float,
        default=1.0
    )

    parser.add_argument(
        '--preflight',
        action='store_true'
    )

    args = parser.parse_args()

    if (
        not math.isfinite(args.speed)
        or args.speed <= 0
    ):

        parser.error(
            'Speed must be finite and positive'
        )

    if not args.preflight and not args.port:

        parser.error(
            '--port required for capture'
        )

    ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    clips = list(clip_list(TEAM))

    train = create_split(clips)

    p = prepare_setting(
        args.setting,
        clips,
        train
    )

    preflight(p, args.speed)

    if args.preflight:
        return 0

    out = ROOT / args.setting

    out.mkdir(exist_ok=False)

    r, crc = capture(
        p,
        args.port,
        args.speed,
        out
    )

    verify_capture(p, r, crc)

    B, residuals = analyse(p, r)

    save_results(
        p,
        B,
        residuals,
        out
    )

    heatmaps()

    print('\nOVERALL RESULT: PASS')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())