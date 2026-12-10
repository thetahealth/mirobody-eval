# License of the MedCalc-Bench data in this directory

The files in this directory (`full.jsonl`, `sample.jsonl`) are adapted from **MedCalc-Bench**:

> Nikhil Khandekar, Qiao Jin, Guangzhi Xiong, et al. *MedCalc-Bench: Evaluating Large Language
> Models for Medical Calculations.* arXiv:2406.12036, 2024.
> https://github.com/ncbi-nlp/MedCalc-Bench

MedCalc-Bench is released under the **Creative Commons Attribution-ShareAlike 4.0 International
License (CC BY-SA 4.0)**: its patient notes include PMC-Patients, which is CC BY-SA 4.0, and the
authors release the whole dataset under the same license
(https://github.com/ncbi-nlp/MedCalc-Bench#license).

**Changes made here:** the test set (`datasets/test_data.csv`, 1,100 rows) was converted to
mirobody-eval BenchItem JSONL by `generator/medcalc/converter.py` — fields renamed and an answer
type added per calculator; `sample.jsonl` is a 50-row subset of it.

These adapted files are licensed under **CC BY-SA 4.0**, not under the MIT License that covers the
code of this repository. License text: https://creativecommons.org/licenses/by-sa/4.0/legalcode
