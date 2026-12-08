# Generative-AI Use Disclosure (Handbook §7)

This disclosure summarizes generative-AI usage for AIAA 4220 Project 3 (Track 2: BabyAI ABC Attention Fusion) in accordance with Handbook §7.

## 1. Tools and Purposes
- **AI coding assistants** (*Cursor*, *Codex*, and *Antigravity*): used for code scaffolding, refactoring, debugging, plotting/typesetting scripts, and English language polishing.
- **Web search**: used to verify bibliographic citations for BabyAI, MiniGrid, Gated-Attention, 2D relative position bias, Relational Deep RL, and FiLM.

## 2. Human Ownership and Verification
- **Joint human research ownership**: All architectural design choices (joint co-design of Modules A, B, and C by Yuming Zhang, Enzheng Zhu, and Fanxi Jin), experimental protocols, and scientific conclusions were led by the team.
- **End-to-end execution and verification**: Every reported metric in the repository, presentation, and written report was generated directly from executed on-disk `4090` checkpoints and verified via `study.validate_results()`, `branches/b6_georel_unified/make_summary.py`, and direct JSON cross-checks. No fabricated or unexecuted numbers appear anywhere in the submission.
- **Full team comprehension**: All three team members reviewed this disclosure and can independently explain the complete pipeline, code, experiments, and limitations.
