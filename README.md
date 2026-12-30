# Audio deepfake detection with AASIST (ASVspoof 2019 LA)

A PyTorch implementation of AASIST, a spectro-temporal graph attention network for detecting spoofed (AI-generated or converted) speech, trained on the ASVspoof 2019 Logical Access dataset. Includes a short comparison of three anti-spoofing approaches and why AASIST was chosen.

## Results (5 epochs, dev set)

| Metric | Value |
|---|---|
| Accuracy | 77.0% |
| Equal Error Rate (EER) | 24.8% |

This is a short 5-epoch run (about 1–1.5 hours on a Kaggle GPU), well short of the paper's training budget, so the numbers are a baseline, not a reproduction of the paper's results. They are dev-set numbers from the original run. The code now also loads the eval-set labels, so a re-run reports eval-set EER too. t-DCF isn't reported, because it needs the official ASVspoof scoring script.

## How it works
- **Front end:** SincConv filters on raw waveforms
- **Graph attention:** separate spectral and temporal graphs, combined in a heterogeneous graph with a master node
- **Graph pooling:** keeps the most informative nodes
- **Class imbalance:** inverse-frequency class weights in the loss (the data is skewed toward spoofed audio)

## Approaches compared
1. **X-vectors (TDNN):** speaker-verification embeddings on LFCC/CQCC features. Light and modular, but depends on hand-crafted features.
2. **RawNet2:** end-to-end on raw audio with SincNet filters, residual blocks and a GRU. No feature engineering, heavier to run.
3. **AASIST:** graph attention across time and frequency. Strongest reported results on ASVspoof 2019, so this is the one implemented here.

## Next steps
- Train longer and tune learning rate and batch size
- Add noise and speed augmentation
- Score with the official ASVspoof t-DCF script
- Try x-vector features alongside the graph attention

## Run it
The notebook runs on Kaggle: [public Kaggle notebook](https://www.kaggle.com/code/arkaprabharay/asvspoof2019-with-aasist).
1. Get the [ASVspoof 2019 LA dataset](https://datashare.ed.ac.uk/handle/10283/3336).
2. Add the `flac` files and `protocols` folder to the notebook with **Add data**.
3. Run `asvspoof2019-with-aasist.ipynb`.

Dependencies are in `requirements.txt` (pre-installed on Kaggle).

## License
MIT
