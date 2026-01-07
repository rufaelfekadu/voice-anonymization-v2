# Voice anonymization

python=3.12

## Getting started

### Prep env
```bash
conda create -n voice-an python=3.12
conda activate voice-an
pip install -r requirements.txt
```

### Download data

```bash
mkdir data && cd data
wget https://openslr.trmal.net/resources/60/dev-clean.tar.gz
tar -xf dev-clean.tar.gz
```

### Prepare data
```bash
python build_pairs.py --libritts_root data/LibriTTS --out_dir outputs --seed 42
```
