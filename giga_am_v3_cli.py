"""One media file → one UTF-8 transcript, using the original GigaAM v3."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def transcribe(source: Path, workdir: Path) -> str:
    import gigaam
    import imageio_ffmpeg
    import soundfile
    import torch
    from gigaam.vad_utils import segment_audio_file
    from tqdm import tqdm

    # Upstream invokes "ffmpeg" by name. Expose the pip-bundled executable
    # inside this run's temporary directory, including on Windows.
    binary = Path(imageio_ffmpeg.get_ffmpeg_exe())
    alias = workdir / ('ffmpeg.exe' if os.name == 'nt' else 'ffmpeg')
    try:
        os.link(binary, alias)
    except OSError:
        shutil.copy2(binary, alias)
    previous_path = os.environ.get('PATH', '')
    models = ROOT / '.models'
    models.mkdir(exist_ok=True)
    os.environ['PATH'] = str(workdir) + os.pathsep + previous_path
    try:
        print('Загрузка модели определения речи…', file=sys.stderr)
        gigaam.load_model('vad', device='cpu', download_root=str(models))
        print('Декодирование звука и разбиение по паузам…', file=sys.stderr)
        segments, _ = segment_audio_file(
            str(source), 16000, device=torch.device('cpu'),
            vad_model_path=str(models / 'vad.ckpt'),
            vad_batch_size=1, strict_limit_duration=25.0,
        )
        if not segments:
            raise RuntimeError('Речь не найдена.')
        print('Загрузка GigaAM v3 E2E RNN-T (CPU, FP32)…', file=sys.stderr)
        model = gigaam.load_model(
            'v3_e2e_rnnt', device='cpu', fp16_encoder=False,
            use_flash=False, download_root=str(models),
        )
        texts = []
        chunk = workdir / 'chunk.wav'
        with tqdm(segments, desc='Распознавание', unit='фрагм.',
                  dynamic_ncols=True, file=sys.stderr) as progress:
            for segment in progress:
                soundfile.write(str(chunk), segment.numpy(), 16000, subtype='FLOAT')
                texts.append(model.transcribe(str(chunk)).text.strip())
        return ' '.join(text for text in texts if text)
    finally:
        os.environ['PATH'] = previous_path


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description='GigaAM v3: медиафайл → UTF-8 TXT.')
    parser.add_argument('input', type=Path, help='аудио- или видеофайл')
    argument = parser.parse_args(argv).input
    try:
        source = argument.expanduser().absolute()
        if not source.is_file() or source.stat().st_size == 0:
            raise ValueError(f'Файл не найден или пуст: {source}')
        if source.suffix.lower() in {'.part', '.ytdl', '.tmp', '.download', '.crdownload'}:
            raise ValueError('Файл ещё скачивается.')
        output = source.with_suffix('.txt')
        if os.path.lexists(output):
            raise FileExistsError(f'Результат уже существует: {output}')
        scratch = ROOT / '.tmp'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            text = transcribe(source, Path(directory)).strip()
        if not text:
            raise RuntimeError('Распознанный текст пуст.')
        # Exclusive creation also protects against another run finishing first.
        destination = output.open('x', encoding='utf-8', newline='\n')
        try:
            with destination:
                destination.write(text + '\n')
        except BaseException:
            output.unlink(missing_ok=True)
            raise
        print(output)
        return 0
    except KeyboardInterrupt:
        print('Обработка прервана.', file=sys.stderr)
        return 130
    except Exception as error:
        detail = str(error)
        if isinstance(error.__cause__, subprocess.CalledProcessError):
            detail = 'FFmpeg не смог прочитать звуковую дорожку. Проверьте файл.'
        print(f'Ошибка: {detail}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
