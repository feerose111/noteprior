Tev1: free-text preference -> top-level Amazon category, with a probability score
================================================================================

Run locally
  1. Install Ollama (0.40.4 or later) and pull a model:
       ollama pull tev1:4b        (recommended; ~4.6 GB, Q8)   or   ollama pull tev1:0.8b   (~0.8 GB)
  2. python tev_top_category.py --model tev1:4b "likes coffee with less sugar"
     {"category": "Grocery & Gourmet Food", "score": 0.97,
      "scores": {"Grocery & Gourmet Food": 0.97, "Kitchen & Dining": 0.03, ...}}
  No extra Python packages needed. Ollama must be running (it serves http://localhost:11434).

Method
  Tev1 takes at most 24 options per question; there are 40 top-level categories.
  Round 1: one request, two questions (20 categories + "none" each), merged into one ranking.
  Round 2 (0.8B only): Tev1 re-decides among the top 5; those probabilities are the scores.
  Each category is given to Tev1 with a short description (in the script) to help it.

Test (80 hand-written notes, labeled by Claude; synthetic, not real users)
                               0.8B (2 rounds)   4B (1 round)
  Top-1 correct                     91%              97%
  Correct in top 3                  97%              99%
  Notes scored >= 0.7               90%              85%
  ...of those, correct              96%              97%
  Time per note, this test box*    ~11 s            ~35 s
  * 2 CPU cores, no GPU, 4B run as the 4-bit build (tev1:4b-q4_K_M) because of memory.
    On a normal laptop/GPU both are much faster; the 4B is roughly 3x slower than the 0.8B.

Recommendation
  Use tev1:4b if the machine has ~6 GB free RAM (or tev1:4b-q4_K_M with ~3.5 GB). It is more
  accurate and its scores are trustworthy (score >= 0.7 was right 97% of the time).
  Use tev1:0.8b only for tight memory/speed budgets; keep the 2-round mode.

Known misses
  Vague notes ("hard to shop for") and notes that span categories ("knits scarves" -> Clothing
  instead of Arts & Crafts; "big TV and surround sound" -> Movies & TV). Treat score < 0.5 as
  "uncertain" and show the top 2-3.

Files
  tev_top_category.py   the classifier (CLI + classify() function)
  test_results.csv      per-note predictions and scores for both models
