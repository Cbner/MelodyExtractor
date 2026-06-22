"""Dynamic Programming melody tracking — the core algorithm.

This module implements a Viterbi-like DP that finds the most likely melody
line through a sequence of spectral frames.  It is the intellectual heart
of the project and the deepest application of course material.

Problem formulation
-------------------
Given T frames, each with up to K candidate pitches, find the sequence
p[0..T-1] that maximises:

  total_score = sum_t salience(t, p[t]) + sum_t transition(p[t-1], p[t])

where  transition(q, p) = -smoothness * |12 * log2(p/q)|  (semitone penalty)

DP recurrence
-------------
  dp[t][p] = salience(t, p) + max_q { dp[t-1][q] + transition(q, p) }

Complexity: O(T * K^2) with K ~15 → ~1.7M operations for 3 min audio.

Additional features:
- Top-K candidate pruning: keep only the best candidates per frame
- Silence pseudo-state: allows the melody to pause (low constant score)
- Backpointer: enables path reconstruction after DP
"""

import numpy as np


# Silence pseudo-frequency — a sentinel value representing "no pitch"
SILENCE_FREQ = 0.0
# Penalty for entering or leaving silence (in score units)
SILENCE_TRANSITION = -20.0
# Base score assigned to the silence state (constant across frames)
SILENCE_SCORE = -120.0


def semitone_distance(f1: float, f2: float) -> float:
    """Compute the distance between two frequencies in semitones.

    |12 * log2(f1 / f2)|

    Parameters
    ----------
    f1, f2 : float
        Frequencies in Hz.  Must be > 0 if not silence.

    Returns
    -------
    float
    """
    return abs(12.0 * np.log2(f1 / f2))


def track_melody(
    scored_frames: list[list[tuple[float, float]]],
    top_k: int = 15,
    smoothness: float = 5.0,
    silence_threshold: float = -100.0,
) -> list[tuple[float, float]]:
    """Find the optimal melody path using dynamic programming.

    Parameters
    ----------
    scored_frames : list[list[tuple[float, float]]]
        scored_frames[t] = [(freq_Hz, salience_score), ...] for each frame,
        sorted by salience descending (from salience.score_all_frames).
    top_k : int
        Number of top candidates to retain per frame (for efficiency).
    smoothness : float
        Penalty weight for large pitch jumps (higher = prefers smoother).
    silence_threshold : float
        If the best candidate's salience is below this, the frame is
        considered "silent" and only the silence state is active.

    Returns
    -------
    melody : list[tuple[float, float]]
        melody[t] = (freq_Hz, salience_score) for each frame.
        (SILENCE_FREQ, 0.0) for silent frames.
    """
    T = len(scored_frames)
    if T == 0:
        return []

    # Build candidate list per frame: top_k pitches + silence sentinel
    # candidates[t] = [(freq, score), ...]  — score here is the LOCAL salience
    candidates_per_frame: list[list[tuple[float, float]]] = []
    for t in range(T):
        frame_cands = scored_frames[t][:top_k]
        # If the best salience is very low, treat frame as silent-only
        if not frame_cands or frame_cands[0][1] < silence_threshold:
            frame_cands = [(SILENCE_FREQ, SILENCE_SCORE)]
        else:
            # Add silence as a possible state
            frame_cands = frame_cands + [(SILENCE_FREQ, SILENCE_SCORE)]
        candidates_per_frame.append(frame_cands)

    # DP tables
    # dp[t][i] = best cumulative score ending with candidate i at frame t
    # back[t][i] = index of previous candidate (at frame t-1)
    dp: list[list[float]] = []
    back: list[list[int]] = []

    # Initialise frame 0
    K0 = len(candidates_per_frame[0])
    dp.append([candidates_per_frame[0][i][1] for i in range(K0)])
    back.append([-1] * K0)

    # Fill DP table for frames 1..T-1
    for t in range(1, T):
        curr_cands = candidates_per_frame[t]
        prev_cands = candidates_per_frame[t - 1]
        prev_dp = dp[t - 1]
        K_curr = len(curr_cands)
        K_prev = len(prev_cands)

        dp_t = [0.0] * K_curr
        back_t = [0] * K_curr

        for i, (f_curr, s_curr) in enumerate(curr_cands):
            best_prev = -np.inf
            best_j = 0
            for j, (f_prev, _) in enumerate(prev_cands):
                # Compute transition penalty
                if f_curr == SILENCE_FREQ and f_prev == SILENCE_FREQ:
                    trans = 0.0  # staying silent costs nothing
                elif f_curr == SILENCE_FREQ or f_prev == SILENCE_FREQ:
                    trans = SILENCE_TRANSITION
                else:
                    trans = -smoothness * semitone_distance(f_prev, f_curr)

                score = prev_dp[j] + trans
                if score > best_prev:
                    best_prev = score
                    best_j = j

            dp_t[i] = s_curr + best_prev
            back_t[i] = best_j

        dp.append(dp_t)
        back.append(back_t)

    # Backtrack: find best ending state
    best_idx = int(np.argmax(dp[-1]))
    melody: list[tuple[float, float]] = []
    for t in range(T - 1, -1, -1):
        freq, score = candidates_per_frame[t][best_idx]
        melody.append((freq, score))
        best_idx = back[t][best_idx]

    melody.reverse()
    return melody
