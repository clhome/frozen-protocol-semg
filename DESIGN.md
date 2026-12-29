# Frozen Protocol Design

This document records the experimental design as fixed on 2026-11-21, before
any results were computed. The protocol was first frozen for GRABMyo; the
identical preprocessing, splitting, modelling and adaptation protocol was
then applied unchanged to Ninapro DB6 as the second benchmark. Dataset-specific
implementation details (CNN capacity, LDA solver settings) are documented in
the paper's Methods.

## Research questions

How large is the cross-day degradation of sEMG gesture recognition (electrode
displacement, sweating, skin state)? How much of the loss can a very small
amount of target-day calibration data, or label-free alignment, recover? Can
the recovered model be deployed within an MCU-class budget after INT8
quantization?

## Data

- GRABMyo v1.1.0 (PhysioNet, DOI 10.13026/89dm-f662): 43 participants x 3
  sessions on different days, 17 classes (16 gestures + rest), 7 trials x 5 s
  per class, 2048 Hz, 28 bipolar channels used (16 forearm + 12 wrist).
- Ninapro DB6 (Ninapro repository, https://ninapro.hevs.ch): 10 participants,
  8 classes (7 grasps + rest), 12 repetitions, 5 days x 2 sessions,
  2000 Hz, 14 Delsys Trigno double-differential electrodes (distributed arrays
  have 16 columns, two empty).

## Preprocessing and splits (frozen)

- Band-pass filter 20-450 Hz, fourth-order Butterworth; 250 ms windows,
  125 ms stride. Window-level classification plus trial-level majority
  voting; both reported.
- Within-session baseline (upper reference): trial-level split inside the
  source session, per participant.
- Cross-day test: train on the source session, test on later sessions of the
  same participants.
- Few-shot calibration: k labelled trials per class from the target session
  (k = 1, 2), test on the remaining trials.
- All splits are at trial level or above; windows from one trial never appear
  on both sides of a split.

## Model set (frozen)

- Classical baseline: Hudgins time-domain features (MAV, WL, ZC, SSC, RMS)
  with LDA.
- Deep baseline: compact 1D-CNN on raw waveform windows (channels x time),
  trained per user and pooled across users.
- Interventions: (i) label-free alignment (CORAL on time-domain features,
  adaptive batch normalization for CNNs); (ii) few-shot calibration /
  fine-tuning; (iii) INT8 static post-training quantization of the pooled
  CNN (size / accuracy / latency reported).

## Pre-registered criteria (fixed before seeing results)

- Feasibility floor: within-session window accuracy >= 85%; below this, debug
  the pipeline before interpreting H1/H2.
- H1 (degradation): cross-day accuracy drops by >= 10 percentage points
  relative to within-session.
- H2 (recovery): few-shot calibration (<= 2 trials per class) recovers
  >= 50% of the loss, or label-free alignment recovers >= 30%.
- Recovery is defined per participant as
  (adapted - base) / (within - base) at trial level; participants with
  |within - base| < 0.02 are excluded from recovery statistics.
- No hyperparameter tuning to rescue results: baseline numbers are reported
  as computed.
