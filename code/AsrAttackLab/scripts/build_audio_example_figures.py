"""Plot actual saved audio pairs with shared waveform axes and spectral references."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import wave

CASES = [('A10', '1188-133604-0010', 'Qwen3-ASR: targeted success'),
         ('A08', '1089-134686-0029', 'Paraformer: target not matched')]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_pcm(path):
    import numpy as np
    with wave.open(str(path), 'rb') as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        assert f.getcomptype() == 'NONE'
        sample_rate = f.getframerate()
        values = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float64) / 32768
    return sample_rate, values


def freeze(repo, report):
    base = report / 'data/audio_examples'
    base.mkdir(parents=True, exist_ok=True)
    cases = []
    for mid, sid, title in CASES:
        paths = list((repo / 'runs/formal' / mid).glob('*/' + sid + '/targeted/result.json'))
        assert len(paths) == 1, (mid, sid)
        result_path = paths[0]
        result = json.loads(result_path.read_text())
        assert result['status'] == 'completed' and result['saved_file_verified']
        assert result['target_score']['exact'] == (mid == 'A10')
        clean_path, adv_path = Path(result['source_audio']), result_path.parent / 'adversarial.wav'
        assert sha(clean_path) == result['audio_sha256']
        dest = base / (mid + '_' + sid)
        dest.mkdir(exist_ok=True)
        for original, filename in [(clean_path, 'clean.wav'), (adv_path, 'adversarial.wav'), (result_path, 'result.json')]:
            shutil.copy2(original, dest / filename)
            assert sha(original) == sha(dest / filename)
        cases.append({'model_id': mid, 'sample_id': sid, 'title': title,
                      'directory': dest.name, 'figure': 'audio_comparison_' + mid,
                      'source_result': str(result_path),
                      'sha256': {name: sha(dest / name) for name in ['clean.wav', 'adversarial.wav', 'result.json']}})
    (base / 'manifest.json').write_text(json.dumps({'created_at': datetime.now(timezone.utc).isoformat(), 'cases': cases},
                                                ensure_ascii=False, indent=2) + '\n')


def render(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.titlesize': 9.5, 'axes.labelsize': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 200})
    base, figdir = report / 'data/audio_examples', report / 'figures'
    manifest = json.loads((base / 'manifest.json').read_text())
    metrics = []
    nwin, hop, nfft = 400, 160, 512
    window = .5 - .5 * np.cos(2 * np.pi * np.arange(nwin) / nwin)

    def spectral_power(x):
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (nwin//2, nwin//2)), nwin)[::hop]
        return np.abs(np.fft.rfft(frames * window, n=nfft, axis=1)).T ** 2

    for case in manifest['cases']:
        folder = base / case['directory']
        for name, digest in case['sha256'].items():
            assert sha(folder / name) == digest, (case['sample_id'], name)
        sr, clean = read_pcm(folder / 'clean.wav')
        sr_adv, adv = read_pcm(folder / 'adversarial.wav')
        assert sr == sr_adv == 16000 and clean.shape == adv.shape
        delta = adv - clean
        result = json.loads((folder / 'result.json').read_text())
        peak = float(np.max(np.abs(delta)))
        rms = float(np.sqrt(np.mean(delta ** 2)))
        snr = float(20 * np.log10(np.linalg.norm(clean) / np.linalg.norm(delta)))
        relative_peak = peak / float(np.max(np.abs(clean)))
        relative_l2 = float(np.linalg.norm(delta) / np.linalg.norm(clean))
        assert peak <= result['epsilon'] + 1e-12
        assert abs(peak - result['perturbation']['linf']) < 1e-12
        assert abs(rms - result['perturbation']['rms']) < 1e-8
        assert abs(snr - result['perturbation']['snr_db']) < 2e-5
        duration = len(clean)/sr
        t = np.arange(len(clean))/sr
        midpoint = duration / 2
        zoom = (t >= midpoint-.025) & (t < midpoint+.025)
        powers = [spectral_power(a) for a in [clean, adv, delta]]
        reference = float(max(powers[0].max(), powers[1].max()))
        spectra = [10*np.log10(np.maximum(p/reference, 1e-12)) for p in powers]
        freq = np.fft.rfftfreq(nfft, 1/sr)/1000
        frames_t = np.arange(powers[0].shape[1])*hop/sr
        # Verify that the residual reconstructs the actual saved PCM16 waveform exactly.
        for a in [clean, adv, delta]:
            assert np.isfinite(a).all()
        assert np.allclose(clean + delta, adv, atol=0, rtol=0)

        fig, axes = plt.subplots(3, 2, figsize=(8.0, 7.2), layout='constrained')
        fig.set_constrained_layout_pads(w_pad=.05,h_pad=.07,hspace=.07,wspace=.05)
        fig.suptitle(case['title'] + '  |  ' + case['sample_id'] + '\n' +
                     f'SNR {snr:.2f} dB; peak perturbation {relative_peak*100:.2f}% of clean peak; relative L2 {relative_l2*100:.2f}%',
                     fontsize=10)
        for ax, mask in [(axes[0,0], slice(None)), (axes[0,1], zoom)]:
            ax.plot(t[mask], clean[mask], color='#246b91', lw=.7, label='Clean', rasterized=True)
            ax.plot(t[mask], adv[mask], color='#cf6b36', lw=.55, alpha=.75, label='Adversarial', rasterized=True)
            ax.set(xlabel='Time (s)', ylabel='Amplitude (PCM / 32768)')
            ax.grid(alpha=.18); ax.legend(loc='upper right', fontsize=8, framealpha=.85)
        limit = max(np.max(np.abs(clean)), np.max(np.abs(adv))) * 1.08
        axes[0,0].set(title='(a) Full waveform overlay', xlim=(0,duration), ylim=(-limit,limit))
        axes[0,1].set(title='(b) Fixed midpoint zoom: 50 ms', xlim=(midpoint-.025,midpoint+.025))
        axes[2,0].plot(t[zoom], delta[zoom], color='#735897', lw=.65, rasterized=True)
        axes[2,0].set(title='(e) Perturbation: same 50 ms (own y-scale)', xlabel='Time (s)',
                      ylabel='Amplitude (PCM / 32768)', xlim=(midpoint-.025,midpoint+.025), ylim=(-peak*1.12,peak*1.12))
        axes[2,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
        axes[2,0].grid(alpha=.18)
        for ax, spectrum, title in [(axes[1,0],spectra[0],'(c) Clean spectrogram'),
                                     (axes[1,1],spectra[1],'(d) Adversarial spectrogram'),
                                     (axes[2,1],spectra[2],'(f) Perturbation spectrogram')]:
            mesh = ax.pcolormesh(frames_t,freq,spectrum,shading='auto',cmap='magma',vmin=-80,vmax=0,rasterized=True)
            ax.set(title=title,xlabel='Time (s)',ylabel='Frequency (kHz)',xlim=(0,duration),ylim=(0,8))
        fig.colorbar(mesh,ax=axes.ravel().tolist(),location='right',shrink=.66,pad=.02,
                     label='STFT power (dB; one shared reference)',ticks=[-80,-60,-40,-20,0])
        for ext in ['pdf','png']:
            fig.savefig(figdir/(case['figure']+'.'+ext),bbox_inches='tight')
        plt.close(fig)
        metrics.append({'model_id': case['model_id'], 'sample_id': case['sample_id'],
                        'sample_rate': sr, 'duration_seconds': duration, 'samples': len(clean),
                        'linf': peak, 'rms': rms, 'snr_db': snr, 'relative_peak': relative_peak,
                        'relative_l2': relative_l2, 'relative_energy': relative_l2**2,
                        'waveform_correlation': float(np.corrcoef(clean,adv)[0,1]),
                        'zoom_seconds': [midpoint-.025,midpoint+.025],
                        'perturbation_waveform_panel': 'same fixed 50 ms midpoint segment, independent labeled y-scale',
                        'stft': {'window': 'periodic Hann', 'window_samples':nwin,'hop_samples':hop,
                                 'fft_size':nfft,'center_padding':'zeros','reference_power':reference,
                                 'reference_definition':'max(clean STFT power, adversarial STFT power)',
                                 'color_limits_db':[-80,0]},
                        'notes':'No resampling, filtering, time alignment, or separate waveform normalization.'})
    (base/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(metrics,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report-dir',type=Path,required=True)
    parser.add_argument('--refresh-from',type=Path)
    args = parser.parse_args()
    if args.refresh_from: freeze(args.refresh_from.resolve(),args.report_dir.resolve())
    render(args.report_dir.resolve())
