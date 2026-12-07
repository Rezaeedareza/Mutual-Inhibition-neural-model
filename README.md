# Mutual-Inhibition-neural-model
Speed-accuracy tradeoff and decision confidence in a mutual-inhibition neural model
This repository contains the Python code used to generate the results in the paper:

**Speed-accuracy tradeoff and decision confidence in a mutual-inhibition neural model**  
Reza Rezaee  
Department of Physics, Isfahan University of Technology, Isfahan, Iran

---

## Description

This code implements a simple two-population mutual-inhibition neural model to study the joint effects of mutual inhibition strength on:

- Decision accuracy (psychometric function)
- Reaction time (speed-accuracy tradeoff)
- Decision confidence (absolute activity difference at choice)

The model consists of two competing excitatory populations with self-excitation and mutual inhibition. Decisions are made when one population reaches a fixed threshold.

---

## Model Equations

The dynamics of the two populations \(E_A\) and \(E_B\) are given by:

\[
\tau \dot{E}_A = -E_A + f(w_+ E_A - w_- E_B + I_0 + I_{ev}) + \sigma \xi_A(t)
\]

\[
\tau \dot{E}_B = -E_B + f(w_+ E_B - w_- E_A + I_0 - I_{ev}) + \sigma \xi_B(t)
\]

where \(f(x)\) is a sigmoid activation function.

---

## Requirements

- Python 3.8+
- numpy
- matplotlib
- pandas
- tqdm

Install dependencies with:

```bash
pip install numpy matplotlib pandas tqdm
