[简体中文](https://github.com/chengshu228/MassSpectra/blob/main/README.md)　|　[**English**](https://github.com/chengshu228/MassSpectra/blob/main/README.en.md)

# From mass spectra to molecular structures

This project treats a sequence of mass spectral peaks as the source language and a SMILES molecular string as the target language. Two experiments compare recurrent and attention-based models for generating candidate structures.

[Research overview](https://chengshu228.github.io/en/projects/spectra/)

**The implementations live on two branches.** Use the links below to open the model and training code directly from `main`.

| Branch | Implementation | Training script |
| --- | --- | --- |
| [Seq2Seq](https://github.com/chengshu228/MassSpectra/tree/seq2seq) | [Recurrent encoder and decoder](https://github.com/chengshu228/MassSpectra/blob/seq2seq/seq_to_seq.py) | [train.py](https://github.com/chengshu228/MassSpectra/blob/seq2seq/train.py) |
| [Transformer](https://github.com/chengshu228/MassSpectra/tree/transformer) | [Multi-head attention, encoder and decoder](https://github.com/chengshu228/MassSpectra/blob/transformer/transformer.py) | [train_transformer.py](https://github.com/chengshu228/MassSpectra/blob/transformer/train_transformer.py) |

## From data to predictions

1. Compare [spectrum preprocessing](https://github.com/chengshu228/MassSpectra/blob/transformer/prepare_mass_spectra.py) and [SMILES preprocessing](https://github.com/chengshu228/MassSpectra/blob/transformer/prepare_smiles.py) to see how inputs and targets are paired.
2. Review [vocabulary construction](https://github.com/chengshu228/MassSpectra/blob/transformer/build_vocab.py) and [token frequency plots](https://github.com/chengshu228/MassSpectra/tree/transformer/figure) for rare tokens.
3. Check the [configuration](https://github.com/chengshu228/MassSpectra/blob/transformer/config.py) for sequence lengths and batch size, then inspect the training scripts and [test notebook](https://github.com/chengshu228/MassSpectra/blob/transformer/test.ipynb).

## Get the code

```bash
git clone --branch transformer https://github.com/chengshu228/MassSpectra.git
cd MassSpectra
git switch seq2seq
```

The first two lines open the Transformer branch. The last line is optional and switches to the recurrent baseline.

Before training, install PyTorch and `d2l`, provide paired spectrum–SMILES records and update `data_loc` in the [Transformer configuration](https://github.com/chengshu228/MassSpectra/blob/transformer/config.py). The configuration sets `pad_smiles` to 200 and `tgt_num_steps` to 100. Inspect preprocessing and sequence truncation separately when comparing long molecules.

Keep the vocabulary and split fixed across branches. The repository does not include a complete pretrained inference checkpoint. Check each predicted string for chemical validity and agreement with its spectrum.
